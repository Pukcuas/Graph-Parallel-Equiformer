"""Audit actual QM9 cache row identities against the preserved split sets.

The upstream cache iterates raw records in order, while splits.npz arrays are
permutations used for membership. These two orders must not be conflated.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import sha256, write_json


def audit(source, root):
    import json
    manifest_path = root / "qm9/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rows = {}
    for split in ("train", "val", "test"):
        file = source / "qm9/processed" / (("valid" if split=="val" else split)+"_one_hot.pt")
        data, slices = torch.load(file, map_location="cpu", weights_only=False)
        if "_store" not in data.__dict__:
            from torch_geometric.data import Data
            data = Data(**{key:value for key,value in data.__dict__.items() if value is not None})
        ids = data.index.reshape(-1).numpy().astype(np.int64)
        directory = root / "qm9" / split
        assert np.array_equal(np.load(directory/"target.npy"), data.y[:,1].numpy().astype(np.float64))
        assert np.array_equal(np.load(directory/"ptr.npy"), slices["pos"].numpy())
        assert len(ids) == len(np.unique(ids)) and np.all(np.diff(ids)>0)
        rows[split] = ids.copy()
        del data, slices
    universe = np.sort(np.concatenate(list(rows.values())))
    assert len(universe) == len(np.unique(universe)) == 130831
    splits = dict(np.load(source / "qm9/splits.npz"))
    audit_rows = {}
    for split,key in (("train","idx_train"),("val","idx_valid"),("test","idx_test")):
        ids = rows[split]
        canonical = np.searchsorted(universe, ids).astype(np.int64)
        assert np.array_equal(np.sort(canonical), np.sort(splits[key])), "Processed cache membership differs from saved split"
        directory = root / "qm9" / split
        old = sha256(directory / "sample_id.npy")
        np.save(directory / "sample_id.npy", ids)
        np.save(directory / "split_member_id.npy", canonical)
        for name in ("sample_id.npy", "split_member_id.npy"):
            file = directory/name
            manifest["splits"][split]["files"][name] = dict(bytes=file.stat().st_size, sha256=sha256(file))
        audit_rows[split] = dict(samples=len(ids), first_raw_record_ids=ids[:5].tolist(),
                                first_filtered_split_ids=canonical[:5].tolist(), split_membership_verified=True,
                                previous_sample_id_sha256=old, sample_id_sha256=sha256(directory/"sample_id.npy"))
    manifest["sample_id_source"] = "Original processed Data.index: ascending raw QM9 record IDs"
    manifest["split_member_id_source"] = "Ordinal in the sorted union of characterized raw records; exact saved split membership verified"
    manifest["identity_audit"] = audit_rows
    write_json(manifest_path, manifest)
    write_json(root / "qm9/identity_audit.json", audit_rows)
    print("QM9_IDENTITY_AUDIT", audit_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if list((args.data.parent/"runs/full").glob("*/*/metrics.jsonl")):
        raise RuntimeError("Cannot alter prepared sample identities during full training")
    audit(args.source, args.data)
