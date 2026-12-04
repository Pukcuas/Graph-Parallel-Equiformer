"""Compare real model predictions, DDP gradients and AdamW updates to one GPU."""

import argparse
import copy
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from .common import initialize, locate_data, make_model, make_optimizer, MEAN, STD, write_json
from .data import IS2REGraphs, collate_graphs, synthetic_graph


def discrepancy(actual, expected):
    difference = (actual - expected).abs()
    return {"max_abs": float(difference.max()),
            "scaled_max": float(difference.max() / max(1.0, float(expected.abs().max())))}


def compare_dictionaries(actual, expected):
    worst = {"name": "", "max_abs": 0.0, "scaled_max": 0.0}
    for name, reference in expected.items():
        if name not in actual:
            raise AssertionError("Missing gradient/parameter: " + name)
        error = discrepancy(actual[name], reference)
        if error["scaled_max"] > worst["scaled_max"]:
            worst = dict(error, name=name)
    return worst


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["tiny", "paper"], default="tiny")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--samples", type=int, default=0)
    args = parser.parse_args()
    rank, world, device = initialize(args.seed)
    if world < 2:
        raise ValueError("Run with torchrun and at least two GPUs")
    sample_count = args.samples or world + 3  # also test uneven per-rank sample counts
    if sample_count < world:
        raise ValueError("This numerical probe requires at least one sample per rank")
    if args.data_dir:
        train, _ = locate_data(args.data_dir)
        dataset = IS2REGraphs(train)
        items = [dataset[i] for i in range(sample_count)]
        source = "official OC20 IS2RE 100k"
    else:
        items = [synthetic_graph(i) for i in range(sample_count)]
        source = "synthetic periodic fixture (not an OC20 accuracy experiment)"
    for item in items:
        item.sample_weight = torch.ones(1)
    whole = collate_graphs(items).to(device)
    reference = make_model(args.profile, device, dropout=args.dropout)
    initial = {k: v.detach().cpu().clone() for k, v in reference.state_dict().items()}
    result = {"profile": args.profile, "source": source, "world_size": world,
              "dropout": args.dropout, "samples": len(items), "adam_epsilon": 1e-6, "modes": {}}
    if rank == 0:
        reference.train()
        reference.set_context(args.seed, 3)
        optimizer = make_optimizer(reference, 2e-4, 1e-3)
        predictions = []
        loss_value = 0.0
        for item in items:
            batch = collate_graphs([item]).to(device)
            prediction = reference(batch)
            target = (batch.y_relaxed.reshape(-1, 1) - MEAN) / STD
            loss = (prediction - target).abs().sum() / len(items)
            loss.backward()
            loss_value += float(loss)
            predictions.append(prediction.detach().cpu())
        ref_prediction = torch.cat(predictions)
        ref_gradients = {k: p.grad.detach().cpu().clone()
                         for k, p in reference.named_parameters() if p.grad is not None}
        optimizer.step()
        ref_updated = {k: p.detach().cpu().clone() for k, p in reference.named_parameters()}
        result["reference_loss"] = loss_value
        print("Single-GPU reference complete", flush=True)
    del reference
    torch.cuda.empty_cache()
    dist.barrier()

    for mode in ["ddp", "graph"]:
        started = time.perf_counter()
        candidate = make_model(args.profile, device, graph_parallel=mode == "graph", dropout=args.dropout)
        candidate.load_state_dict(initial)
        candidate.set_context(args.seed, 3)
        optimizer = make_optimizer(candidate, 2e-4, 1e-3)
        ddp = DDP(candidate, device_ids=[device.index], broadcast_buffers=False)
        candidate.train()
        batch = whole if mode == "graph" else collate_graphs(items[rank::world]).to(device)
        prediction = ddp(batch)
        target = (batch.y_relaxed.reshape(-1, 1) - MEAN) / STD
        loss = (prediction - target).abs().sum() / len(items)
        if mode == "ddp":
            loss = loss * world
        loss.backward()
        gradients = {k: p.grad.detach().cpu().clone()
                     for k, p in candidate.named_parameters() if p.grad is not None}
        optimizer.step()
        if mode == "ddp":
            gathered = [None for _ in range(world)]
            dist.all_gather_object(gathered, (list(range(rank, len(items), world)), prediction.detach().cpu()))
            full_prediction = torch.empty((len(items), 1))
            for indices, values in gathered:
                full_prediction[indices] = values
        else:
            full_prediction = prediction.detach().cpu()
        partitions = None
        if mode == "graph":
            partitions = [None for _ in range(world)]
            dist.all_gather_object(partitions, candidate.last_partition)
            assert sum(p["owned_nodes"] for p in partitions) == whole.num_nodes
            assert sum(p["owned_edges"] for p in partitions) == whole.edge_index.shape[1]
            assert partitions[0]["cross_partition_edges"] > 0
        if rank == 0:
            updated = {k: p.detach().cpu() for k, p in candidate.named_parameters()}
            report = {
                "prediction": discrepancy(full_prediction, ref_prediction),
                "gradients": compare_dictionaries(gradients, ref_gradients),
                "adamw_update": compare_dictionaries(updated, ref_updated),
                "seconds": time.perf_counter() - started,
            }
            if partitions is not None:
                report["partitions"] = partitions
            report["passed"] = (
                report["prediction"]["scaled_max"] <= 3e-5
                and report["gradients"]["scaled_max"] <= 3e-4
                and report["adamw_update"]["scaled_max"] <= 1e-5
            )
            result["modes"][mode] = report
            print(mode, json.dumps(report), flush=True)
        del ddp, candidate, optimizer, gradients
        torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        result["passed"] = all(v["passed"] for v in result["modes"].values())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print("Verification:", args.output, "passed:", result["passed"], flush=True)
        passed = result["passed"]
    else:
        passed = True
    flag = torch.tensor(int(passed), device=device)
    dist.broadcast(flag, 0)
    dist.destroy_process_group()
    if not flag.item():
        raise SystemExit("Numerical verification failed; training is not authorized by this check")


if __name__ == "__main__":
    main()
