"""Numerical gate on real molecules, including force-loss double backward.

Checks independent native forward, uneven data sharding, zero-weight tails,
true within-molecule partitions, gradients and repeated AdamW updates. This
is a correctness probe, not evidence of lossless full training trajectories.
"""
import argparse
import gc
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_cluster import radius_graph

from .common import initialize, make_model, make_optimizer, sha256, source_digest, write_json
from .data import GlobalBatches, Molecules, collate, metadata
from .train import objective


def discrepancy(actual, expected):
    actual, expected = actual.double(), expected.double()
    delta = actual - expected
    return {"max_abs": float(delta.abs().max()),
            "scaled_max": float(delta.abs().max() / max(1.0, float(expected.abs().max()))),
            "relative_l2": float(delta.norm() / expected.norm().clamp_min(1e-30))}


def compare_parameters(actual, expected):
    if set(actual) != set(expected):
        raise AssertionError("Parameter/gradient membership differs: " + str(set(actual) ^ set(expected)))
    worst = {"name": "", "scaled_max": 0.0, "max_abs": 0.0, "relative_l2": 0.0}
    squared_delta, squared_ref = 0.0, 0.0
    for name in expected:
        error = discrepancy(actual[name], expected[name])
        if error["scaled_max"] >= worst["scaled_max"]:
            worst = dict(name=name, **error)
        squared_delta += float((actual[name].double() - expected[name].double()).square().sum())
        squared_ref += float(expected[name].double().square().sum())
    worst["global_relative_l2"] = (squared_delta / max(squared_ref, 1e-60)) ** 0.5
    return worst


def snapshot(model, gradients=False):
    return {name: (parameter.grad if gradients else parameter).detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if not gradients or parameter.grad is not None}


def check_sampler():
    cases = []
    for size, batch_size in [(11, 11), (6, 8), (950, 8), (110000, 128)]:
        single = list(GlobalBatches(size, batch_size, seed=42))
        shards = [list(GlobalBatches(size, batch_size, rank, 8, seed=42)) for rank in range(8)]
        for step, reference in enumerate(single):
            actual = [index for rank in range(8) for index, count in shards[rank][step] if index is not None]
            expected = [index for index, count in reference]
            assert sorted(actual) == sorted(expected) and len(actual) == len(set(actual))
            assert all(count == len(expected) for rank in range(8) for index, count in shards[rank][step])
        evaluation = [i for rank in range(8) for i in range(rank, size, 8)]
        assert sorted(evaluation) == list(range(size))
        cases.append(dict(size=size, global_batch=batch_size, steps=len(single), passed=True))
    return cases


def native_check(model, dataset, device, task):
    model.eval()
    batch = collate([dataset[i] for i in range(2)]).to(device)
    expected_edges = radius_graph(batch.pos, r=5.0, batch=batch.batch, max_num_neighbors=1000)
    key = lambda edge: (edge[1] * batch.num_nodes + edge[0]).sort().values
    assert torch.equal(key(expected_edges), key(batch.edge_index)), "Prepared graph differs from native radius graph"
    with torch.no_grad():
        energy, force = model(batch, create_graph=False)
        if task == "qm9":
            native = model.model(None, batch.pos, batch.batch, batch.z).reshape(-1)
            native_force = None
        else:
            native, native_force = model.model(batch.z, batch.pos.clone(), batch.batch)
            native = native.reshape(-1)
    report = {"energy": discrepancy(energy.detach(), native.detach()), "graph_topology_equal": True}
    if force is not None:
        report["force"] = discrepancy(force.detach(), native_force.detach())
        # One central difference of the scalar energy independently checks the
        # sign and derivative. All graph boundaries are held fixed here.
        position = batch.pos.clone()
        epsilon = 1e-5
        position[0, 0] += epsilon
        with torch.no_grad(): plus = model.energy(batch, position).sum()
        position[0, 0] -= 2 * epsilon
        with torch.no_grad(): minus = model.energy(batch, position).sum()
        report["force_finite_difference_abs"] = float((-(plus - minus) / (2 * epsilon) - force[0, 0]).abs())
    report["passed"] = (report["energy"]["scaled_max"] <= 1e-10 and
                         (force is None or (report["force"]["scaled_max"] <= 1e-10 and
                                            report["force_finite_difference_abs"] <= 1e-7)))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("qm9", "md17"), required=True)
    parser.add_argument("--profile", choices=("tiny", "paper"), default="tiny")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rank, world, device = initialize(args.seed)
    if world != 8:
        raise ValueError("This gate requires all eight GPUs")
    dataset = Molecules(args.data, args.task, "train", dtype="float64")
    normalization = metadata(args.data, args.task)["normalization"]
    result = dict(task=args.task, profile=args.profile, precision="float64", steps=args.steps,
                  world_size=world, seed=args.seed, samples_per_step=[11, 6, 8],
                  sampler_checks=check_sampler() if rank == 0 else None, modes={},
                  gate_code_sha256=source_digest(), manifest_sha256=sha256(args.data / args.task / "manifest.json"))
    directory = args.output.parent / (args.output.stem + "_snapshots")
    if rank == 0: directory.mkdir(parents=True, exist_ok=True)
    reference = make_model(args.task, "float64", tiny=args.profile == "tiny").to(device)
    initial = {key: value.detach().cpu().clone() for key, value in reference.state_dict().items()}
    if rank == 0:
        result["native_check"] = native_check(reference, dataset, device, args.task)
        if not result["native_check"]["passed"]:
            write_json(args.output, result)
            raise AssertionError("Native forward/force check failed")
        optimizer = make_optimizer(reference, args.task)
        reference.train()
        for step in range(args.steps):
            count = [11, 6, 8][step % 3]
            items = [dataset[(step * 11 + i) % len(dataset)] for i in range(count)]
            reference.set_context(args.seed, step + 3)
            optimizer.zero_grad(set_to_none=True)
            predictions, forces = [], []
            torch.cuda.synchronize()
            began = time.perf_counter()
            for start in range(0, count, args.micro_batch_size):
                batch = collate(items[start:start+args.micro_batch_size]).to(device)
                prediction, force = reference(batch)
                loss, _ = objective(prediction, force, batch, normalization, args.task)
                (loss / count).backward()
                predictions.append(prediction.detach().cpu())
                if force is not None: forces.append(force.detach().cpu())
            gradients = snapshot(reference, gradients=True)
            optimizer.step()
            torch.cuda.synchronize()
            torch.save(dict(prediction=torch.cat(predictions), force=torch.cat(forces) if forces else None,
                            gradients=gradients, parameters=snapshot(reference),
                            compute_seconds=time.perf_counter()-began), directory / (str(step) + ".pt"))
            print("REFERENCE", args.task, args.profile, step, flush=True)
        del optimizer
    del reference
    gc.collect(); torch.cuda.empty_cache(); dist.barrier()
    for mode in ("ddp", "graph"):
        graph = mode == "graph"
        candidate = make_model(args.task, "float64", graph_parallel=graph, tiny=args.profile == "tiny").to(device)
        candidate.load_state_dict(initial)
        optimizer = make_optimizer(candidate, args.task)
        distributed = DDP(candidate, device_ids=[device.index], broadcast_buffers=False)
        reports = []
        for step in range(args.steps):
            count = [11, 6, 8][step % 3]
            all_items = [dataset[(step * 11 + i) % len(dataset)] for i in range(count)]
            indices = list(range(count)) if graph else list(range(rank, count, world))
            items = [all_items[i] for i in indices]
            # All DDP ranks get an equal number of padded microbatches. The
            # padding still participates in collectives, but has zero loss.
            if not graph:
                while len(items) < (count + world - 1) // world:
                    padded = dataset[0]; padded.sample_weight.zero_(); items.append(padded)
            candidate.train(); candidate.set_context(args.seed, step + 3)
            optimizer.zero_grad(set_to_none=True)
            predictions, forces = [], []
            torch.cuda.synchronize(); began = time.perf_counter()
            for start in range(0, len(items), args.micro_batch_size):
                batch = collate(items[start:start+args.micro_batch_size]).to(device)
                # Each microbatch is synchronized in this small probe; the
                # training pilot also exercises no_sync accumulation.
                prediction, force = distributed(batch)
                loss, _ = objective(prediction, force, batch, normalization, args.task)
                (loss / count * (1 if graph else world)).backward()
                predictions.append(prediction.detach().cpu())
                if force is not None: forces.append(force.detach().cpu())
            gradients = snapshot(candidate, gradients=True)
            optimizer.step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - began
            payload = (indices, torch.cat(predictions)[:len(indices)],
                       torch.cat(forces) if forces else None)
            gathered = [None] * world
            dist.all_gather_object(gathered, payload)
            partitions = [None] * world
            if graph: dist.all_gather_object(partitions, candidate.last_partition)
            if rank == 0:
                expected = torch.load(directory / (str(step) + ".pt"), weights_only=False)
                if graph:
                    full_prediction, full_force = payload[1], payload[2]
                    assert sum(part["owned_nodes"] for part in partitions) == partitions[0]["nodes"]
                    assert sum(part["owned_edges"] for part in partitions) == partitions[0]["edges"]
                    assert partitions[0]["cross_partition_edges"] > 0
                else:
                    full_prediction = torch.empty(count, dtype=torch.float64)
                    force_by_sample = [None] * count
                    for ids, prediction, force in gathered:
                        full_prediction[ids] = prediction
                        offset = 0
                        for i in ids:
                            n = all_items[i].num_nodes
                            if force is not None: force_by_sample[i] = force[offset:offset+n]
                            offset += n
                    full_force = torch.cat(force_by_sample) if args.task == "md17" else None
                report = dict(step=step + 1, real_samples=count,
                              prediction=discrepancy(full_prediction, expected["prediction"]),
                              gradients=compare_parameters(gradients, expected["gradients"]),
                              adamw_update=compare_parameters(snapshot(candidate), expected["parameters"]),
                              compute_seconds=seconds, reference_compute_seconds=expected["compute_seconds"])
                if full_force is not None: report["force"] = discrepancy(full_force, expected["force"])
                if graph: report["partitions"] = partitions
                report["passed"] = (report["prediction"]["scaled_max"] <= 1e-10 and
                                    report["gradients"]["scaled_max"] <= 1e-8 and
                                    report["adamw_update"]["scaled_max"] <= 1e-9 and
                                    (full_force is None or report["force"]["scaled_max"] <= 1e-10))
                reports.append(report)
                print("VERIFY", mode, json.dumps(report), flush=True)
            del gradients
        if rank == 0: result["modes"][mode] = reports
        del distributed, candidate, optimizer
        gc.collect(); torch.cuda.empty_cache(); dist.barrier()
    passed = True
    if rank == 0:
        result["passed"] = result["native_check"]["passed"] and all(
            report["passed"] for reports in result["modes"].values() for report in reports)
        result["limits"] = dict(prediction_scaled_max=1e-10, force_scaled_max=1e-10,
                                parameter_gradient_scaled_max=1e-8, adamw_parameter_scaled_max=1e-9)
        write_json(args.output, result)
        passed = result["passed"]
        print("GATE", str(args.output), passed, flush=True)
    flag = torch.tensor(int(passed), device=device)
    dist.broadcast(flag, 0); dist.destroy_process_group()
    if not flag.item(): raise SystemExit("Numerical gate failed")


if __name__ == "__main__":
    main()
