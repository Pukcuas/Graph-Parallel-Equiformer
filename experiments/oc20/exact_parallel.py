"""OC20 graph partitioning with differentiable communication after every layer.

Each destination node and all of its incoming periodic edges have one owner.
Features are exchanged before the next message-passing layer. Halo nodes keep
their original graph IDs, and only owned nodes contribute to the energy pool.
This reference implementation communicates dense feature buffers; it favors
correctness over sparse-halo communication optimizations.
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_reduce
from e3nn import o3


class StableEdgeDropout(nn.Module):
    """Bernoulli masks keyed by sample/edge/head/layer, independent of rank.

This makes the stochastic operation comparable under both data and graph
parallelism. The epoch and sample IDs, rather than process RNG order, determine
the mask. It has the same inverted-dropout scaling as torch.nn.Dropout.
"""

    def __init__(self, p, layer):
        super().__init__()
        self.p = p
        self.layer = layer
        self.keys = None
        self.context_seed = 0

    def forward(self, inputs):
        if not self.training or not self.p:
            return inputs
        if self.keys is None or self.keys.numel() != inputs.shape[0]:
            raise RuntimeError("Missing global edge identities for reproducible dropout")
        heads = torch.arange(inputs.shape[1], device=inputs.device, dtype=torch.int64)
        x = (self.keys[:, None] + heads[None, :] * 104729
             + self.layer * 130363 + self.context_seed * 49999) & 0x7FFFFFFF
        for _ in range(3):
            x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0x7FFFFFFF
        x = x ^ (x >> 16)
        keep = x.to(torch.float64) / 2147483648.0 >= self.p
        return inputs * keep[..., None].to(inputs.dtype) / (1.0 - self.p)


def install_stable_dropout(model):
    for i, block in enumerate(model.blocks):
        if block.ga.alpha_dropout is not None:
            block.ga.alpha_dropout = StableEdgeDropout(block.ga.alpha_dropout.p, i)


def edge_keys(data, edge_index):
    graph_ids = data.batch[edge_index[1]]
    counts = torch.bincount(graph_ids, minlength=data.num_graphs)
    starts = counts.cumsum(0) - counts
    ordinal = torch.arange(edge_index.shape[1], device=edge_index.device) - starts[graph_ids]
    # PyG offsets attributes whose names contain "index" when batching. A
    # sample identity must therefore use a name such as sample_id instead.
    samples = data.sample_id.reshape(-1).long()
    return samples[graph_ids] * 1000003 + ordinal


def partition_nodes(edge_index, batch, num_nodes, parts, device):
    """Partition once on rank zero, then broadcast ownership on the GPU."""
    owners = torch.empty(num_nodes, dtype=torch.long, device=device)
    if dist.get_rank() == 0:
        import pymetis
        adjacency = [set() for _ in range(num_nodes)]
        for source, destination in edge_index.detach().cpu().t().tolist():
            if source != destination:
                adjacency[source].add(destination)
                adjacency[destination].add(source)
        # Partition every atomic system itself. Partitioning a disconnected
        # batch as one graph can merely assign whole systems to GPUs and would
        # not exercise the requested within-graph halo communication.
        assignments = [0] * num_nodes
        graph_ids = batch.detach().cpu().tolist()
        for graph in sorted(set(graph_ids)):
            nodes = [i for i, value in enumerate(graph_ids) if value == graph]
            local_index = {node: i for i, node in enumerate(nodes)}
            local_adjacency = [[local_index[n] for n in sorted(adjacency[node])]
                               for node in nodes]
            _, local_assignments = pymetis.part_graph(
                min(parts, len(nodes)), adjacency=local_adjacency,
                options=pymetis.Options(seed=42),
            )
            for node, owner in zip(nodes, local_assignments):
                assignments[node] = owner
        owners.copy_(torch.tensor(assignments, device=device))
    dist.broadcast(owners, src=0)
    return owners


class ExactOC20(nn.Module):
    def __init__(self, model, graph_parallel=False):
        super().__init__()
        if model.norm_layer != "layer":
            raise ValueError("Exact partitioning currently requires node-local layer normalization")
        if model.use_auxiliary_task or model.use_attention_head:
            raise ValueError("This IS2RE comparison uses the original scalar energy head")
        if model.out_drop or model.proj_drop or model.drop_path_rate:
            raise ValueError("Only edge attention dropout is currently keyed across partitions")
        self.model = model
        self.graph_parallel = graph_parallel
        self.context_seed = 0
        self.last_partition = {}
        install_stable_dropout(model)

    def set_context(self, seed, epoch):
        self.context_seed = int(seed) + int(epoch) * 1000003

    def forward(self, data):
        model = self.model
        data = model._forward_otf_graph(data)
        edges, vectors, lengths, _ = model._forward_use_pbc(data)
        keys = edge_keys(data, edges)
        if not self.graph_parallel:
            for block in model.blocks:
                dropout = block.ga.alpha_dropout
                if isinstance(dropout, StableEdgeDropout):
                    dropout.keys = keys
                    dropout.context_seed = self.context_seed
            return model(data)

        world = dist.get_world_size()
        rank = dist.get_rank()
        owners = partition_nodes(edges, data.batch, data.num_nodes, world, data.pos.device)
        owned = owners == rank
        selected = owned[edges[1]]
        source, destination = edges[:, selected]
        local_keys = keys[selected]
        harmonics = o3.spherical_harmonics(
            l=model.irreps_edge_attr, x=vectors[selected],
            normalize=True, normalization="component",
        )
        numbers = data.atomic_numbers.long()
        atoms, _, _ = model.atom_embed(numbers)
        tags, _, _ = model.tag_embed(data.tags.long())
        radial = model.rbf(lengths[selected], numbers, source, destination)
        if model.use_atom_edge_attr:
            src_attr, _, _ = model.edge_src_embed(numbers)
            dst_attr, _, _ = model.edge_dst_embed(numbers)
            radial = torch.cat((src_attr[source], dst_attr[destination], radial), dim=1)
        degree = model.edge_deg_embed(
            atoms, harmonics, radial, source, destination, data.batch,
        )
        mask = owned[:, None].to(atoms.dtype)
        features = all_reduce((atoms + tags + degree) * mask, op=dist.ReduceOp.SUM)
        attributes = (model.attr_embed(numbers)[0] if model.attr_embed is not None
                      else torch.ones_like(atoms[:, :1]))

        for block in model.blocks:
            dropout = block.ga.alpha_dropout
            if isinstance(dropout, StableEdgeDropout):
                dropout.keys = local_keys
                dropout.context_seed = self.context_seed
            local = block(
                node_input=features, node_attr=attributes,
                edge_src=source, edge_dst=destination,
                edge_attr=harmonics, edge_scalars=radial, batch=data.batch,
            )
            features = all_reduce(local * mask, op=dist.ReduceOp.SUM)
        features = model.norm(features, batch=data.batch)
        energies = model.head(features) * mask
        energies = model.scale_scatter(energies, data.batch, dim=0, dim_size=data.num_graphs)
        self.last_partition = {
            "nodes": data.num_nodes, "owned_nodes": int(owned.sum()),
            "edges": edges.shape[1], "owned_edges": int(selected.sum()),
            "cross_partition_edges": int((owners[edges[0]] != owners[edges[1]]).sum()),
            "owned_nodes_per_graph": torch.bincount(data.batch[owned], minlength=data.num_graphs).tolist(),
        }
        # Every rank evaluates the same scalar loss. Differentiable reductions
        # sum its adjoints; DDP's parameter-gradient average cancels that factor.
        # No extra multiplication of the loss by world_size is appropriate.
        return all_reduce(energies, op=dist.ReduceOp.SUM)
