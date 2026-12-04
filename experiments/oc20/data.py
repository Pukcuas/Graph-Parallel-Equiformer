"""Read official IS2RE labels and retain complete periodic neighbor graphs."""

import bisect
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data
from ocpmodels.common.utils import radius_graph_pbc


def collate_graphs(items):
    return Batch.from_data_list(items)


def periodic_graph(data, radius, max_neighbors):
    data.num_nodes = len(data.atomic_numbers)
    batch = Batch.from_data_list([data])
    edges, offsets, neighbors = radius_graph_pbc(batch, radius, max_neighbors)
    data.edge_index = edges
    data.cell_offsets = offsets
    data.neighbors = neighbors.reshape(1)
    return data


class IS2REGraphs(Dataset):
    def __init__(self, path, limit=0, radius=5.0, max_neighbors=500):
        self.path = Path(path)
        self.paths = [self.path] if self.path.is_file() else sorted(self.path.rglob("*.lmdb"))
        if not self.paths:
            raise FileNotFoundError("No IS2RE LMDB files at " + str(path))
        self.lengths = []
        self.environments = None
        for path in self.paths:
            env = self.connect(path)
            with env.begin() as txn:
                raw = txn.get(b"length")
                length = int(pickle.loads(raw)) if raw is not None else env.stat()["entries"]
                # Do not count non-sample metadata keys as examples.
                if raw is None:
                    while length and txn.get(str(length - 1).encode()) is None:
                        length -= 1
                self.lengths.append(length)
            env.close()
        self.cumulative = np.cumsum(self.lengths).tolist()
        self.length = min(limit, self.cumulative[-1]) if limit else self.cumulative[-1]
        self.radius = radius
        self.max_neighbors = max_neighbors

    @staticmethod
    def connect(path):
        return lmdb.open(str(path), subdir=False, readonly=True, lock=False,
                         readahead=False, meminit=False, max_readers=256)

    def __len__(self):
        return self.length

    def __getstate__(self):
        state = self.__dict__.copy()
        state["environments"] = None
        return state

    def __getitem__(self, index):
        global_count = 1
        if isinstance(index, tuple):
            index, global_count = index
        weight = 0.0 if index is None else 1.0
        index = 0 if index is None else int(index)
        if self.environments is None:
            self.environments = [self.connect(path) for path in self.paths]
        shard = bisect.bisect_right(self.cumulative, index)
        offset = index - (self.cumulative[shard - 1] if shard else 0)
        with self.environments[shard].begin() as txn:
            raw = txn.get(str(offset).encode())
        if raw is None:
            raise IndexError("Missing IS2RE sample %d" % index)
        sample = pickle.loads(raw)
        if "_store" not in sample.__dict__:
            sample = Data(**{k: v for k, v in sample.__dict__.items() if v is not None})
        if not hasattr(sample, "y_relaxed") or sample.y_relaxed is None:
            raise ValueError("IS2RE requires y_relaxed; S2EF energy is not a replacement")
        # Retain only the inputs and label used for IS2RE, not relaxed positions.
        data = Data(
            pos=sample.pos.float(), atomic_numbers=sample.atomic_numbers.long(),
            tags=sample.tags.long(), cell=sample.cell.float().reshape(1, 3, 3),
            natoms=torch.tensor([len(sample.atomic_numbers)], dtype=torch.long),
            y_relaxed=torch.as_tensor(sample.y_relaxed).float().reshape(1),
            sample_id=torch.tensor([index], dtype=torch.long),
            sample_weight=torch.tensor([weight]),
            global_count=torch.tensor([global_count]),
        )
        return periodic_graph(data, self.radius, self.max_neighbors)


def synthetic_graph(index=0, n=24):
    """A periodic test fixture, never used as scientific training data."""
    generator = torch.Generator().manual_seed(500 + index)
    data = Data(
        pos=torch.rand(n, 3, generator=generator) * 7,
        atomic_numbers=torch.randint(1, 25, (n,), generator=generator),
        tags=torch.randint(0, 3, (n,), generator=generator),
        cell=(torch.eye(3) * 8).reshape(1, 3, 3),
        natoms=torch.tensor([n]), y_relaxed=torch.tensor([-1.0 + index * 0.1]),
        sample_id=torch.tensor([index]), num_nodes=n,
    )
    return periodic_graph(data, 3.5, 500)
