"""Read-only packed molecular inputs, fixed splits, complete sorted graphs."""
from functools import lru_cache
from pathlib import Path
import json
import math

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Batch, Data


def collate(items):
    return Batch.from_data_list(items)


def molecular_edges(pos):
    delta = pos[:, None, :] - pos[None, :, :]
    squared = np.sum(delta * delta, axis=-1)
    destination, source = np.nonzero((squared < 25.0) & ~np.eye(len(pos), dtype=bool))
    return np.stack((source, destination)).astype(np.int16)


def owners(edges, num_nodes):
    import pymetis
    adjacency = [set() for _ in range(num_nodes)]
    for source, destination in edges.T:
        adjacency[int(source)].add(int(destination))
        adjacency[int(destination)].add(int(source))
    _, membership = pymetis.part_graph(min(8, num_nodes), adjacency=[sorted(row) for row in adjacency],
                                      options=pymetis.Options(seed=42))
    return np.asarray(membership, dtype=np.int8)


class Molecules(Dataset):
    def __init__(self, root, task, split, limit=0, dtype="float64"):
        self.directory = Path(root) / task / split
        self.arrays = {path.stem: np.load(path, mmap_mode="r") for path in self.directory.glob("*.npy")}
        if not self.arrays:
            raise FileNotFoundError(str(self.directory))
        self.length = min(limit, len(self.arrays["target"])) if limit else len(self.arrays["target"])
        self.dtype = getattr(torch, dtype)
        self.task = task

    def __len__(self):
        return self.length

    @lru_cache(maxsize=2048)
    def get(self, index):
        arrays = self.arrays
        start, end = map(int, arrays["ptr"][index:index + 2])
        edge_start, edge_end = map(int, arrays["edge_ptr"][index:index + 2])
        data = Data(pos=torch.tensor(arrays["pos"][start:end], dtype=self.dtype),
                    z=torch.tensor(arrays["z"][start:end], dtype=torch.long),
                    y=torch.tensor([arrays["target"][index]], dtype=self.dtype),
                    sample_id=torch.tensor([int(arrays["sample_id"][index])]),
                    owner=torch.tensor(arrays["owner"][start:end], dtype=torch.long),
                    edge_index=torch.tensor(arrays["edges"][:, edge_start:edge_end], dtype=torch.long),
                    edge_ordinal=torch.arange(edge_end - edge_start, dtype=torch.long),
                    num_nodes=end-start)
        if self.task == "md17":
            data.dy = torch.tensor(arrays["force"][start:end], dtype=self.dtype)
        return data

    def __getitem__(self, index):
        count = 1
        if isinstance(index, tuple):
            index, count = index
        padded = index is None
        data = self.get(0 if padded else int(index)).clone()
        data.sample_weight = torch.tensor([0.0 if padded else 1.0], dtype=self.dtype)
        data.global_count = torch.tensor([count])
        return data


class GlobalBatches(Sampler):
    def __init__(self, size, batch_size, rank=0, world=1, graph=False, seed=42):
        self.size, self.batch_size = size, batch_size
        self.rank, self.world, self.graph, self.seed, self.epoch = rank, world, graph, seed, 0

    def __len__(self):
        return math.ceil(self.size / self.batch_size)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist()
        for start in range(0, self.size, self.batch_size):
            indices = order[start:start+self.batch_size]
            count = len(indices)
            if not self.graph:
                indices += [None] * ((-count) % self.world)
                indices = indices[self.rank::self.world]
            yield [(index, count) for index in indices]


def metadata(root, task):
    return json.loads((Path(root) / task / "manifest.json").read_text())
