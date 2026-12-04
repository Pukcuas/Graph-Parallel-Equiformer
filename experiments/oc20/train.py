"""Comparable single-GPU, DDP and graph-parallel OC20 IS2RE training.

Global sample order, global batch size, optimizer steps, normalization, learning
rate and sample-keyed dropout are independent of GPU count. Training tails use
zero-weight padding; validation is never padded or duplicated.
"""

import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Sampler

from .common import initialize, locate_data, make_model, make_optimizer, model_configuration, MEAN, STD, write_json
from .data import IS2REGraphs, collate_graphs


class GlobalBatches(Sampler):
    def __init__(self, size, batch_size, rank, world, graph_parallel, seed):
        self.size, self.batch_size = size, batch_size
        self.rank, self.world = rank, world
        self.graph_parallel, self.seed, self.epoch = graph_parallel, seed, 0

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        order = torch.randperm(self.size, generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        for start in range(0, self.size, self.batch_size):
            global_indices = order[start:start + self.batch_size]
            count = len(global_indices)
            if self.graph_parallel:
                indices = global_indices
            else:
                padded = global_indices + [None] * ((-count) % self.world)
                indices = padded[self.rank::self.world]
            yield [(index, count) for index in indices]


def learning_rate(step, steps_per_epoch, args):
    epoch = step / steps_per_epoch
    if args.warmup_epochs and epoch < args.warmup_epochs:
        return args.lr * (0.2 + 0.8 * epoch / args.warmup_epochs)
    progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
    return args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


@torch.no_grad()
def evaluate(model, loader, device, rank, world, graph_parallel):
    model.eval()
    stats = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        batch = batch.to(device)
        prediction = model(batch).reshape(-1) * STD + MEAN
        error = (prediction - batch.y_relaxed.reshape(-1)).abs()
        if not graph_parallel or rank == 0:
            stats += torch.stack((error.double().sum(), (error < 0.02).double().sum(),
                                  torch.tensor(len(error), dtype=torch.float64, device=device)))
    if world > 1:
        dist.all_reduce(stats)
    return {"energy_mae_ev": float(stats[0] / stats[2]),
            "ewt_percent": float(100 * stats[1] / stats[2]), "samples": int(stats[2])}


def append_metrics(directory, record):
    with (directory / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
    csv_path = directory / "metrics.csv"
    exists = csv_path.exists()
    with csv_path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(record))
        if not exists:
            writer.writeheader()
        writer.writerow(record)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "ddp", "graph"], required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=["paper", "tiny"], default="paper")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--warmup-epochs", type=float, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-every", type=int, default=25)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    args = parser.parse_args()
    rank, world, device = initialize(args.seed)
    if args.mode == "single" and world != 1:
        raise ValueError("Single-GPU baseline must use one process")
    if args.mode != "single" and world < 2:
        raise ValueError("Parallel runs require multiple processes")
    graph_parallel = args.mode == "graph"
    args.output.mkdir(parents=True, exist_ok=True)
    train_path, val_paths = locate_data(args.data_dir)
    train_data = IS2REGraphs(train_path, args.train_limit)
    val_data = IS2REGraphs(val_paths["val_id"], args.val_limit)
    sampler = GlobalBatches(len(train_data), args.global_batch_size, rank, world, graph_parallel, args.seed)
    loader_options = dict(num_workers=args.workers, collate_fn=collate_graphs,
                          pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_data, batch_sampler=sampler, **loader_options)
    val_indices = range(len(val_data)) if graph_parallel else range(rank, len(val_data), world)
    val_loader = DataLoader(val_data, batch_size=args.eval_batch_size,
                            sampler=val_indices, **loader_options)
    model = make_model(args.profile, device, graph_parallel, args.dropout)
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    distributed = DDP(model, device_ids=[device.index], broadcast_buffers=False) if world > 1 else model
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(world_size=world, train_samples=len(train_data), val_samples=len(val_data),
                  normalization={"mean": MEAN, "std": STD}, model=model_configuration(args.profile),
                  parameter_count=sum(p.numel() for p in model.parameters()),
                  train_path=str(train_path), validation_path=str(val_paths["val_id"]),
                  pytorch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device),
                  adam_epsilon=1e-6,
                  dropout_semantics="sample/edge/head/layer/epoch keyed Bernoulli masks",
                  gradient_semantics="DDP mean, sample-weighted global loss; differentiable graph collectives",
                  evaluation_semantics="unique validation samples, no distributed padding")
    if rank == 0:
        write_json(args.output / "config.json", config)
        print("CONFIG", json.dumps(config), flush=True)
    epoch_start = 0
    elapsed_offset = 0.0
    best_mae = float("inf")
    checkpoint = args.output / "checkpoint_latest.pt"
    if args.resume and checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epoch_start = state["epoch"]
        elapsed_offset = state["elapsed_seconds"]
        best_mae = state["best_mae"]
    elif (args.output / "metrics.jsonl").exists():
        raise FileExistsError("Existing metrics require --resume or a new output directory")
    began = time.perf_counter()
    if epoch_start == 0:
        initial = evaluate(model, val_loader, device, rank, world, graph_parallel)
        if rank == 0:
            record = dict(epoch=0, optimizer_steps=0, elapsed_seconds=0.0,
                          train_seconds=0.0, train_energy_mae_ev=None,
                          val_energy_mae_ev=initial["energy_mae_ev"], val_ewt_percent=initial["ewt_percent"],
                          val_samples=initial["samples"], samples_per_second=None,
                          peak_memory_mib=None, learning_rate=args.lr * 0.2)
            append_metrics(args.output, record)
            print("METRICS", json.dumps(record), flush=True)
    stop_epoch = min(args.epochs, args.stop_after_epoch or args.epochs)
    for epoch in range(epoch_start, stop_epoch):
        sampler.epoch = epoch
        model.train()
        model.set_context(args.seed, epoch)
        stats = torch.zeros(2, dtype=torch.float64, device=device)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
        train_started = time.perf_counter()
        for step, cpu_batch in enumerate(train_loader):
            global_step = epoch * len(train_loader) + step
            lr = learning_rate(global_step, len(train_loader), args)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            samples = cpu_batch.to_data_list()
            global_count = int(samples[0].global_count[0])
            chunks = [samples[start:start + args.micro_batch_size]
                      for start in range(0, len(samples), args.micro_batch_size)]
            for micro, items in enumerate(chunks):
                batch = collate_graphs(items).to(device, non_blocking=True)
                synchronize = micro == len(chunks) - 1
                context = nullcontext() if world == 1 or synchronize else distributed.no_sync()
                with context:
                    prediction = distributed(batch).reshape(-1)
                    target = (batch.y_relaxed.reshape(-1) - MEAN) / STD
                    weights = batch.sample_weight.reshape(-1)
                    error = (prediction - target).abs()
                    loss = (error * weights).sum() / global_count
                    if world > 1 and not graph_parallel:
                        loss = loss * world
                    loss.backward()
                if not graph_parallel or rank == 0:
                    stats[0] += (error.detach().double() * weights).sum() * STD
                    stats[1] += weights.double().sum()
            optimizer.step()
            if rank == 0 and (step % args.print_every == 0 or step + 1 == len(train_loader)):
                print("STEP", json.dumps({"epoch": epoch + 1, "step": step + 1,
                      "steps": len(train_loader), "lr": lr,
                      "local_train_mae_ev": float(stats[0] / stats[1].clamp_min(1))}), flush=True)
        torch.cuda.synchronize(device)
        duration = torch.tensor(time.perf_counter() - train_started, dtype=torch.float64, device=device)
        peak = torch.tensor(torch.cuda.max_memory_allocated(device) / 1048576, dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(stats)
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        validation = evaluate(model, val_loader, device, rank, world, graph_parallel)
        elapsed = time.perf_counter() - began + elapsed_offset
        if rank == 0:
            record = dict(epoch=epoch + 1, optimizer_steps=(epoch + 1) * len(train_loader),
                          elapsed_seconds=elapsed, train_seconds=float(duration),
                          train_energy_mae_ev=float(stats[0] / stats[1]),
                          val_energy_mae_ev=validation["energy_mae_ev"],
                          val_ewt_percent=validation["ewt_percent"], val_samples=validation["samples"],
                          samples_per_second=float(stats[1] / duration), peak_memory_mib=float(peak),
                          learning_rate=lr)
            append_metrics(args.output, record)
            improved = validation["energy_mae_ev"] < best_mae
            best_mae = min(best_mae, validation["energy_mae_ev"])
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "epoch": epoch + 1, "elapsed_seconds": elapsed,
                     "best_mae": best_mae, "config": config}
            temp = checkpoint.with_suffix(".tmp")
            torch.save(state, temp)
            temp.replace(checkpoint)
            if improved:
                torch.save(state, args.output / "checkpoint_best.pt")
            write_json(args.output / "status.json", dict(state="running", **record))
            print("METRICS", json.dumps(record), flush=True)
        if world > 1:
            dist.barrier()
    if rank == 0:
        write_json(args.output / "status.json", {"state": "complete" if stop_epoch == args.epochs else "checkpointed",
                   "epochs_completed": stop_epoch, "epochs_requested": args.epochs,
                   "best_val_energy_mae_ev": best_mae, "elapsed_seconds": time.perf_counter() - began + elapsed_offset})
        print("TRAINING COMPLETE" if stop_epoch == args.epochs else "EPOCH CHECKPOINT COMPLETE", args.output, flush=True)
    if stop_epoch == args.epochs and not args.train_limit:
        # Only the complete training runs receive the full extrapolation report.
        best = torch.load(args.output / "checkpoint_best.pt", map_location=device)
        model.load_state_dict(best["model"])
        final = {"checkpoint_epoch": best["epoch"], "splits": {}}
        for split, path in val_paths.items():
            dataset = IS2REGraphs(path)
            indices = range(len(dataset)) if graph_parallel else range(rank, len(dataset), world)
            loader = DataLoader(dataset, batch_size=args.eval_batch_size,
                                sampler=indices, **loader_options)
            final["splits"][split] = evaluate(model, loader, device, rank, world, graph_parallel)
        if rank == 0:
            write_json(args.output / "final_all_validation_splits.json", final)
            print("ALL VALIDATION SPLITS", json.dumps(final), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
