"""Short precision-cost measurements; never reported as accuracy experiments."""
import argparse
import gc
from pathlib import Path
import time

import torch

from .common import initialize, make_model, make_optimizer, write_json
from .data import Molecules, collate, metadata
from .train import objective


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--tasks", nargs="+", choices=("qm9", "md17"), default=["qm9", "md17"])
    parser.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=["float32", "float64"])
    args = parser.parse_args()
    rank, world, device = initialize(42)
    if world != 1: raise ValueError("The precision benchmark uses one GPU")
    results = {}
    for task in args.tasks:
        results[task] = {}
        for dtype in args.dtypes:
            initialize(42)
            dataset = Molecules(args.data, task, "train", dtype=dtype)
            ids = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))[:args.batch_size].tolist()
            batch = collate([dataset[i] for i in ids]).to(device)
            normalization = metadata(args.data, task)["normalization"]
            model = make_model(task, dtype).to(device)
            model.train()
            optimizer = make_optimizer(model, task)
            losses = []
            for step in range(args.steps + 2):
                model.set_context(42, step)
                if step == 2:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    began = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                prediction, force = model(batch)
                loss, _ = objective(prediction, force, batch, normalization, task)
                loss = loss / args.batch_size
                loss.backward(); optimizer.step()
                losses.append(float(loss.detach()))
            torch.cuda.synchronize()
            seconds = time.perf_counter() - began
            result = dict(measured_steps=args.steps, warmup_steps=2, batch_size=args.batch_size,
                          sampling="first global training batch, seed 42", nodes=batch.num_nodes, edges=batch.edge_index.shape[1],
                          compute_seconds=seconds, seconds_per_step=seconds/args.steps,
                          samples_per_second=args.steps*args.batch_size/seconds,
                          peak_allocated_mib=torch.cuda.max_memory_allocated()/1048576,
                          losses=losses)
            results[task][dtype] = result
            write_json(args.output, results)
            print("BENCHMARK", task, dtype, result, flush=True)
            del model, optimizer, prediction, force, loss, batch, dataset
            gc.collect(); torch.cuda.empty_cache()
        if "float32" in results[task] and "float64" in results[task]:
            results[task]["float64_time_ratio"] = (results[task]["float64"]["seconds_per_step"] /
                                                   results[task]["float32"]["seconds_per_step"])
        write_json(args.output, results)


if __name__ == "__main__":
    main()
