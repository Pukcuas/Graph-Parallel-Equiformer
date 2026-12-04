"""Reconstruct the inputs consumed by the archived molecular data packer."""
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np

from .common import sha256


MD17_URL = "https://www.quantum-machine.org/gdml/data/npz/md17_aspirin.npz"
MD17_SHA256 = "af4ce531bf8cf07610c0bd876cb5b321f3c301d2365720967d98d45e1db1f748"


def prepare_source(task, source):
    if task == "qm9":
        from rdkit import Chem  # The Equiformer cache builder reads the original SDF.
        from datasets.pyg.qm9 import QM9

        for split in ("train", "valid", "test"):
            QM9(str(source), split, feature_type="one_hot", torchmd_net_split=True)
        return

    raw = source / "raw" / "md17_aspirin.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=source) as staging:
        candidate = raw if raw.exists() else Path(staging) / raw.name
        if not candidate.exists():
            urlretrieve(MD17_URL, candidate)
        if sha256(candidate) != MD17_SHA256:
            raise ValueError(f"MD17 aspirin SHA-256 mismatch: {candidate}")
        if candidate != raw:
            candidate.replace(raw)

        # The original aspirin trajectory has 211,762 frames in file order.
        order = np.random.default_rng(42).permutation(211762)
        train, val, test = np.split(order, [950, 1000])
        expected = dict(idx_train=train, idx_val=val, idx_test=test)
        splits = source / "splits.npz"
        if splits.exists():
            with np.load(splits) as saved:
                if set(saved.files) != set(expected) or any(
                    not np.array_equal(saved[key], values) for key, values in expected.items()
                ):
                    raise ValueError(f"Existing aspirin split differs from the paper: {splits}")
        else:
            temporary = Path(staging) / splits.name
            np.savez(temporary, **expected)
            temporary.replace(splits)
