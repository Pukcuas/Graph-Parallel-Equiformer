"""Pack molecular inputs and destination ownership for the paper experiments."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import torch

from .common import SETTINGS, sha256, write_json
from .data import molecular_edges, owners


def save_split(directory, pos, z, targets, ids, ptr, forces=None):
    directory.mkdir(parents=True, exist_ok=True)
    edges, membership, edge_ptr = [], [], [0]
    for i in range(len(targets)):
        begin, end = map(int, ptr[i:i+2])
        graph = molecular_edges(pos[begin:end])
        edges.append(graph)
        membership.append(owners(graph, end-begin))
        edge_ptr.append(edge_ptr[-1] + graph.shape[1])
        if i and i % 10000 == 0:
            print("GRAPH_PREPARATION",str(directory),i,len(targets),flush=True)
    values = dict(pos=pos, z=z, target=targets, sample_id=ids, ptr=ptr,
                  edges=np.concatenate(edges, axis=1), owner=np.concatenate(membership),
                  edge_ptr=np.asarray(edge_ptr, dtype=np.int64))
    if forces is not None:
        values["force"] = forces
    for name, array in values.items():
        np.save(directory / (name + ".npy"), array)
    return {"samples": len(targets), "nodes": len(pos), "edges": edge_ptr[-1],
            "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in directory.glob("*.npy")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=SETTINGS, help="Prepare one task (default: both)")
    parser.add_argument("--from-raw", action="store_true",
                        help="Fetch public inputs and build any missing source caches")
    args = parser.parse_args()
    for task in ([args.task] if args.task else SETTINGS):
        root = args.output / task
        if (root / "manifest.json").exists():
            print("Prepared data already available:", task, flush=True)
            continue
        source = args.source / ("qm9" if task == "qm9" else "md17/aspirin")
        if args.from_raw:
            from .sources import prepare_source
            prepare_source(task, source)
        split_path = source / "splits.npz"
        splits = dict(np.load(split_path))
        combined = np.concatenate(list(splits.values()))
        assert len(np.unique(combined)) == len(combined), "Overlapping dataset splits"
        manifest = {"task": task, "target": SETTINGS[task]["target"], "source": str(source),
                    "prepared_utc": datetime.now(timezone.utc).isoformat(), "radius_angstrom": 5.0,
                    "parts": 8, "split_source": str(split_path), "split_sha256": sha256(split_path),
                    "splits": {}, "sources": {}, "label_units": SETTINGS[task]["unit"],
                    "graph_order": "destination then source; complete radius graph; no neighbor truncation"}
        root.mkdir(parents=True, exist_ok=True)
        np.savez(root / "splits.npz", **splits)
        train_target = None
        if task == "qm9":
            assert {key:len(value) for key,value in splits.items()} == {"idx_train":110000,"idx_valid":10000,"idx_test":10831}
            for split, key in (("train", "idx_train"), ("val", "idx_valid"), ("test", "idx_test")):
                file = source / "processed" / (("valid" if split == "val" else split) + "_one_hot.pt")
                manifest["sources"][str(file)] = {"bytes": file.stat().st_size, "sha256": sha256(file)}
                data, slices = torch.load(file, map_location="cpu", weights_only=False)
                if "_store" not in data.__dict__:
                    from torch_geometric.data import Data
                    data = Data(**{k:v for k,v in data.__dict__.items() if v is not None})
                pos = data.pos.numpy().astype(np.float64)
                z = data.z.numpy().astype(np.int64)
                targets = data.y[:, 1].numpy().astype(np.float64)
                ptr = slices["pos"].numpy().astype(np.int64)
                assert len(targets) == len(splits[key])
                assert np.array_equal(ptr, slices["z"].numpy())
                sample_ids = data.index.reshape(-1).numpy().astype(np.int64)
                assert len(sample_ids) == len(targets) and np.all(np.diff(sample_ids) > 0)
                manifest["sample_id_source"] = "Original processed Data.index; ascending raw QM9 record IDs, not split-array order"
                manifest["splits"][split] = save_split(root / split, pos, z, targets, sample_ids, ptr)
                if split == "train": train_target = targets.copy()
                del data, slices
        else:
            file = source / "raw/md17_aspirin.npz"
            raw = np.load(file)
            manifest["sources"][str(file)] = {"bytes": file.stat().st_size, "sha256": sha256(file)}
            manifest["input_precision"] = "Original official float64 coordinates, energies and forces"
            assert len(splits["idx_train"]) == 950 and len(splits["idx_val"]) == 50
            for split,key in (("train","idx_train"),("val","idx_val"),("test","idx_test")):
                ids = splits[key]
                positions = raw["R"][ids]
                n = positions.shape[1]
                targets = raw["E"][ids].reshape(-1)
                manifest["splits"][split] = save_split(root / split, positions.reshape(-1,3),
                    np.tile(raw["z"].astype(np.int64), len(ids)), targets, ids,
                    np.arange(len(ids)+1,dtype=np.int64)*n, raw["F"][ids].reshape(-1,3))
                if split == "train":train_target=targets.copy()
        manifest["normalization"] = {"mean": float(train_target.mean()), "std": float(train_target.std(ddof=1)),
                                    "source": "training labels only; unbiased standard deviation"}
        write_json(root / "manifest.json", manifest)
        print("DATA_READY",task,json.dumps(manifest["normalization"]),flush=True)


if __name__ == "__main__":
    main()
