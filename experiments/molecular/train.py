"""Matched global batches, unique evaluation, energy + force training."""
import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .common import SETTINGS, initialize, learning_rate, make_model, make_optimizer, sha256, source_digest, state_digest, write_json
from .data import GlobalBatches, Molecules, collate, metadata
from .parallel import deterministic_scatter


def objective(prediction, force, batch, normalization, task):
    mean, std = normalization["mean"], normalization["std"]
    weights = batch.sample_weight.reshape(-1)
    error = (prediction - (batch.y.reshape(-1) - mean) / std).abs()
    per_structure = error
    if task == "md17":
        force_error = force - batch.dy / std
        force_l2 = deterministic_scatter(force_error.norm(dim=-1), batch.batch, dim_size=batch.num_graphs, reduce="mean")
        per_structure = per_structure + SETTINGS[task]["force_weight"] * force_l2
    return (per_structure * weights).sum(), (per_structure.detach() * weights).sum()


def accumulate(stats, prediction, force, batch, normalization):
    weights = batch.sample_weight.reshape(-1)
    std, mean = normalization["std"], normalization["mean"]
    error = (prediction.detach() * std + mean - batch.y.reshape(-1)).abs()
    stats[0] += (error.double() * weights).sum()
    stats[1] += weights.double().sum()
    if force is not None:
        node_weights = weights[batch.batch]
        stats[2] += ((force.detach() * std - batch.dy).abs().double() * node_weights[:, None]).sum()
        stats[3] += node_weights.double().sum() * 3


def metrics(stats, task):
    result = {"energy_mae": float(stats[0] / stats[1]), "samples": int(stats[1])}
    result["force_mae"] = float(stats[2] / stats[3]) if task == "md17" else None
    return result


def evaluate(model, loader, normalization, task, device, rank, world, graph):
    model.eval()
    stats = torch.zeros(4, dtype=torch.float64, device=device)
    for cpu_batch in loader:
        batch = cpu_batch.to(device)
        with torch.no_grad():
            prediction, force = model(batch, create_graph=False)
        if not graph or rank == 0:
            accumulate(stats, prediction, force, batch, normalization)
    if world > 1:
        dist.all_reduce(stats)
    return metrics(stats, task)


def append_record(directory, record):
    with (directory / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    path = directory / "metrics.csv"
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def reconcile_records(directory, epoch, last_record):
    path = directory / "metrics.jsonl"
    if not path.exists():
        return
    records = []
    lines = path.read_text().splitlines()
    for i, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:
                raise
    records = [record for record in records if record["epoch"] <= epoch]
    if not records or records[-1]["epoch"] < epoch:
        records.append(last_record)
    expected = list(range(epoch + 1))
    if [record["epoch"] for record in records] != expected:
        raise ValueError("Checkpoint and metric epochs are inconsistent")
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    with (directory / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=SETTINGS, required=True)
    parser.add_argument("--mode", choices=("single", "ddp", "graph"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--global-batch-size", type=int)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-every", type=int, default=50)
    parser.add_argument("--adam-epsilon", type=float, default=1e-8)
    args = parser.parse_args()
    args.epochs = args.epochs or SETTINGS[args.task]["epochs"]
    args.global_batch_size = args.global_batch_size or SETTINGS[args.task]["batch_size"]
    rank, world, device = initialize(args.seed)
    graph = args.mode == "graph"
    if (args.mode == "single") != (world == 1) or (world > 1 and world != 8):
        raise ValueError("Use exactly one GPU or eight GPUs as configured")
    args.output.mkdir(parents=True, exist_ok=True)
    info = metadata(args.data, args.task)
    normalization = info["normalization"]
    train = Molecules(args.data, args.task, "train", args.train_limit, args.dtype)
    val = Molecules(args.data, args.task, "val", args.val_limit, args.dtype)
    sampler = GlobalBatches(len(train), args.global_batch_size, rank, world, graph, args.seed)
    options = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0, collate_fn=collate)
    loader = DataLoader(train, batch_sampler=sampler, **options)
    indices = range(len(val)) if graph else range(rank, len(val), world)
    val_loader = DataLoader(val, batch_size=args.eval_batch_size, sampler=indices, **options)
    model = make_model(args.task, args.dtype, graph).to(device)
    initial_digest = state_digest(model)
    optimizer = make_optimizer(model, args.task, args.adam_epsilon)
    distributed = DDP(model, device_ids=[device.index], broadcast_buffers=False) if world > 1 else model
    config = {k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}
    config.update(world_size=world, train_samples=len(train), val_samples=len(val),
                  normalization=normalization, task_settings=SETTINGS[args.task],
                  manifest_sha256=sha256(args.data / args.task / "manifest.json"),
                  parameter_count=sum(parameter.numel() for parameter in model.parameters()),
                  model_name=type(model.model).__name__, num_layers=model.model.num_layers,
                  basis_type=model.model.basis_type, pytorch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device), tf32=False,
                  initial_state_sha256=initial_digest,
                  training_source_sha256=source_digest(),
                  reduction="destination-sorted deterministic CSR segment reductions",
                  dropout="sample/edge/head/layer/epoch keyed; QM9 0.2, MD17 0",
                  force_objective="energy L1 + 80 * atom-mean force vector L2, normalized by training energy std",
                  force_metric="component MAE over unique real atoms", evaluation="no padding or duplicated samples",
                  precision_note="FP64 is used in all compared modes to reduce long-term rounding divergence" if args.dtype == "float64" else "FP32")
    checkpoint = args.output / "checkpoint_latest.pt"
    start_epoch, offset, best = 0, 0.0, float("inf")
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        for key in ("task", "mode", "dtype", "epochs", "global_batch_size", "micro_batch_size",
                    "seed", "manifest_sha256", "initial_state_sha256", "training_source_sha256", "adam_epsilon"):
            if state["config"][key] != config[key]:
                raise ValueError("Cannot change resumed configuration: " + key)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, offset, best = state["epoch"], state["elapsed_seconds"], state["best_selection_score"]
        if rank == 0:
            reconcile_records(args.output, start_epoch, state["metrics"])
            latest_score = (state["metrics"]["val_energy_mae"] +
                            (80*state["metrics"]["val_force_mae"] if args.task=="md17" else 0))/normalization["std"]
            if latest_score == best:
                temporary = args.output / "checkpoint_best.tmp"
                torch.save(state, temporary); temporary.replace(args.output / "checkpoint_best.pt")
    elif (args.output / "metrics.jsonl").exists():
        raise FileExistsError("Existing metrics without a checkpoint: use a new directory")
    if rank == 0:
        write_json(args.output / "config.json", config)
        print("CONFIG",json.dumps(config),flush=True)
    began = time.perf_counter()
    if start_epoch == 0:
        initial = evaluate(model, val_loader, normalization, args.task, device, rank, world, graph)
        record = dict(epoch=0, optimizer_steps=0, elapsed_seconds=0.0, train_seconds=0.0, validation_seconds=0.0,
                      train_energy_mae=None, train_force_mae=None, val_energy_mae=initial["energy_mae"],
                      val_force_mae=initial["force_mae"], val_samples=initial["samples"], train_samples=0,
                      train_objective=None, samples_per_second=None, peak_allocated_mib=None,
                      peak_reserved_mib=None, learning_rate=learning_rate(0,args.epochs,args.task))
        if rank == 0:
            append_record(args.output, record)
            print("METRICS",json.dumps(record),flush=True)
    stop = min(args.epochs, args.stop_after_epoch or args.epochs)
    for epoch in range(start_epoch, stop):
        sampler.epoch = epoch
        model.train()
        model.set_context(args.seed, epoch)
        lr = learning_rate(epoch, args.epochs, args.task)
        for group in optimizer.param_groups:group["lr"]=lr
        stats = torch.zeros(5, dtype=torch.float64, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        training_began = time.perf_counter()
        for step, cpu_batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            items = cpu_batch.to_data_list()
            count = int(items[0].global_count.item())
            chunks = [items[start:start+args.micro_batch_size] for start in range(0,len(items),args.micro_batch_size)]
            for micro, chunk in enumerate(chunks):
                batch = collate(chunk).to(device, non_blocking=True)
                sync = world == 1 or micro == len(chunks)-1
                context = nullcontext() if sync else distributed.no_sync()
                with context:
                    prediction, force = distributed(batch)
                    loss_sum, loss_metric = objective(prediction, force, batch, normalization, args.task)
                    loss = loss_sum / count * (world if world > 1 and not graph else 1)
                    loss.backward()
                if not graph or rank == 0:
                    accumulate(stats, prediction, force, batch, normalization)
                    stats[4] += loss_metric.double()
            optimizer.step()
            if rank == 0 and (step % args.print_every == 0 or step+1 == len(loader)):
                print("STEP",json.dumps({"epoch":epoch+1,"step":step+1,"steps":len(loader),"lr":lr,
                       "local_train_mae":float(stats[0]/stats[1].clamp_min(1))}),flush=True)
        torch.cuda.synchronize(device)
        duration = torch.tensor(time.perf_counter()-training_began,dtype=torch.float64,device=device)
        allocated = torch.tensor(torch.cuda.max_memory_allocated(device)/1048576,dtype=torch.float64,device=device)
        reserved = torch.tensor(torch.cuda.max_memory_reserved(device)/1048576,dtype=torch.float64,device=device)
        if world > 1:
            dist.all_reduce(stats)
            for value in (duration,allocated,reserved):dist.all_reduce(value,op=dist.ReduceOp.MAX)
        train_metrics=metrics(stats,args.task)
        validation_began=time.perf_counter()
        validation=evaluate(model,val_loader,normalization,args.task,device,rank,world,graph)
        validation_duration=time.perf_counter()-validation_began
        elapsed=time.perf_counter()-began+offset
        selection=(validation["energy_mae"]+(80*validation["force_mae"] if args.task=="md17" else 0))/normalization["std"]
        record=dict(epoch=epoch+1,optimizer_steps=(epoch+1)*len(loader),elapsed_seconds=elapsed,
                    train_seconds=float(duration),validation_seconds=validation_duration,
                    train_energy_mae=train_metrics["energy_mae"],train_force_mae=train_metrics["force_mae"],
                    val_energy_mae=validation["energy_mae"],val_force_mae=validation["force_mae"],
                    val_samples=validation["samples"],train_samples=train_metrics["samples"],
                    train_objective=float(stats[4]/stats[1]),samples_per_second=float(stats[1]/duration),
                    peak_allocated_mib=float(allocated),peak_reserved_mib=float(reserved),learning_rate=lr)
        if rank == 0:
            improved=selection < best
            best=min(best,selection)
            state=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch+1,
                       optimizer_steps=(epoch+1)*len(loader),elapsed_seconds=elapsed,
                       best_selection_score=best,config=config,metrics=record)
            temporary=checkpoint.with_suffix(".tmp")
            torch.save(state,temporary);temporary.replace(checkpoint)
            if improved:
                temporary=args.output/"checkpoint_best.tmp"
                torch.save(state,temporary);temporary.replace(args.output/"checkpoint_best.pt")
            append_record(args.output,record)
            write_json(args.output/"status.json",dict(state="running",**record))
            print("METRICS",json.dumps(record),flush=True)
        if world > 1:dist.barrier()
    if stop == args.epochs and not args.train_limit:
        state=torch.load(args.output/"checkpoint_best.pt",map_location=device,weights_only=False)
        model.load_state_dict(state["model"])
        test=Molecules(args.data,args.task,"test",dtype=args.dtype)
        indices=range(len(test)) if graph else range(rank,len(test),world)
        test_loader=DataLoader(test,batch_size=args.eval_batch_size,sampler=indices,**options)
        final=evaluate(model,test_loader,normalization,args.task,device,rank,world,graph)
        if rank == 0:
            write_json(args.output/"final_test.json",dict(checkpoint_epoch=state["epoch"],
                       selection="validation only; energy MAE + 80 * component-force MAE for MD17",**final))
            print("FINAL_TEST",json.dumps(final),flush=True)
    if rank == 0:
        write_json(args.output/"status.json",dict(state="complete" if stop==args.epochs else "checkpointed",
                   epochs_completed=stop,epochs_requested=args.epochs,best_selection_score=best,
                   elapsed_seconds=time.perf_counter()-began+offset))
    if world > 1:dist.destroy_process_group()


if __name__ == "__main__":
    main()
