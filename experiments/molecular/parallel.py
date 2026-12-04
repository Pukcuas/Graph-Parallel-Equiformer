"""Full molecular graphs and per-molecule partitions share exactly one path.

All incoming edges belong to their destination owner. Dense differentiable
feature exchange follows each layer. Forces require a separate sum of partial
position derivatives, including differentiable collectives for force training.
"""
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_reduce
from torch_scatter import segment_csr
from e3nn import o3

from experiments.oc20.exact_parallel import StableEdgeDropout, install_stable_dropout


def deterministic_scatter(src, index, dim=0, out=None, dim_size=None, reduce="sum"):
    if dim != 0 or out is not None or reduce not in ("sum", "add", "mean"):
        raise ValueError("Unsupported segmented reduction")
    count = int(index.max()) + 1 if dim_size is None and index.numel() else (dim_size or 0)
    # All prepared edge lists, masks and node pools preserve destination order.
    sizes = torch.bincount(index, minlength=count)
    ptr = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    return segment_csr(src, ptr, reduce="mean" if reduce == "mean" else "sum")


def deterministic_softmax(src, index=None, ptr=None, num_nodes=None, dim=0):
    if index is None or dim != 0:
        raise ValueError("Expected destination-sorted indexed attention")
    count = (int(index[-1]) + 1 if index.numel() else 0) if num_nodes is None else num_nodes
    sizes = torch.bincount(index, minlength=count)
    ptr = torch.cat((sizes.new_zeros(1), sizes.cumsum(0)))
    maximum = segment_csr(src.detach(), ptr, reduce="max")
    exponentials = (src - maximum[index]).exp()
    denominator = segment_csr(exponentials, ptr, reduce="sum")
    return exponentials / (denominator[index] + 1e-16)


def install_deterministic_reductions():
    import nets.graph_attention_transformer as module
    module.scatter = deterministic_scatter
    module.torch_geometric.utils.softmax = deterministic_softmax
    # A small molecule can leave a rank with no edges. Upstream's inferred
    # reshape dimension is ambiguous for zero elements; explicit dimensions
    # preserve the same operations and autograd path for empty ownership.
    module.Vec2AttnHeads.forward = vector_to_heads
    module.AttnHeads2Vec.forward = heads_to_vector


def vector_to_heads(self, x):
    return torch.cat([x[:, start:end].reshape(x.shape[0], self.num_heads, (end-start)//self.num_heads)
                      for start, end in self.mid_in_indices], dim=2)


def heads_to_vector(self, x):
    return torch.cat([x[:, :, start:end].reshape(x.shape[0], x.shape[1]*(end-start))
                      for start, end in self.head_indices], dim=1)


class MolecularParallel(nn.Module):
    def __init__(self, model, task, graph_parallel=False):
        super().__init__()
        self.model, self.task, self.graph_parallel = model, task, graph_parallel
        self.context_seed = 0
        self.last_partition = {}
        if model.norm_layer != "layer" or model.out_drop or model.proj_drop or model.drop_path_rate:
            raise ValueError("This comparison requires node-local normalization and keyed attention dropout")
        install_stable_dropout(model)

    def set_context(self, seed, epoch):
        self.context_seed = int(seed) + int(epoch) * 1000003

    def energy(self, data, pos):
        model = self.model
        rank = dist.get_rank() if self.graph_parallel else 0
        owned = data.owner == rank if self.graph_parallel else torch.ones(data.num_nodes, dtype=torch.bool, device=pos.device)
        selected = owned[data.edge_index[1]]
        source, destination = data.edge_index[:, selected]
        vectors = pos[source] - pos[destination]
        harmonics = o3.spherical_harmonics(model.irreps_edge_attr, vectors, normalize=True, normalization="component")
        numbers = data.z
        if self.task == "qm9":
            numbers = numbers.new_tensor([-1, 0, -1, -1, -1, -1, 1, 2, 3, 4])[numbers]
        atoms = model.atom_embed(numbers)[0]
        radial = model.rbf(vectors.norm(dim=1))
        degree = model.edge_deg_embed(atoms, harmonics, radial, source, destination, data.batch)
        mask = owned[:, None].to(atoms.dtype)
        features = (atoms + degree) * mask
        if self.graph_parallel:
            features = all_reduce(features, op=dist.ReduceOp.SUM)
        attributes = torch.ones_like(atoms[:, :1])
        sample_ids = data.sample_id[data.batch[destination]]
        keys = sample_ids.long() * 1000003 + data.edge_ordinal[selected]
        for block in model.blocks:
            dropout = block.ga.alpha_dropout
            if isinstance(dropout, StableEdgeDropout):
                dropout.keys, dropout.context_seed = keys, self.context_seed
            features = block(node_input=features, node_attr=attributes,
                             edge_src=source, edge_dst=destination,
                             edge_attr=harmonics, edge_scalars=radial, batch=data.batch) * mask
            if self.graph_parallel:
                features = all_reduce(features, op=dist.ReduceOp.SUM)
        features = model.norm(features, batch=data.batch)
        energies = model.head(features) * mask
        energies = model.scale_scatter(energies, data.batch, dim=0, dim_size=data.num_graphs)
        if self.graph_parallel:
            energies = all_reduce(energies, op=dist.ReduceOp.SUM)
            self.last_partition = {
                "nodes": data.num_nodes, "edges": data.edge_index.shape[1],
                "owned_nodes": int(owned.sum()), "owned_edges": int(selected.sum()),
                "cross_partition_edges": int((data.owner[data.edge_index[0]] != data.owner[data.edge_index[1]]).sum()),
            }
        return energies.reshape(-1)

    def forward(self, data, create_graph=None):
        if self.task == "qm9":
            return self.energy(data, data.pos), None
        with torch.enable_grad():
            pos = data.pos.detach().requires_grad_(True)
            energy = self.energy(data, pos)
            world = dist.get_world_size() if self.graph_parallel else 1
            # Replicated scalar outputs create world copies of their adjoints.
            # Divide here before summing partial position gradients, so the
            # resulting force is the derivative of one complete energy.
            force = -torch.autograd.grad(energy, pos, torch.ones_like(energy) / world,
                                         create_graph=self.training if create_graph is None else create_graph,
                                         retain_graph=True)[0]
            if self.graph_parallel:
                force = all_reduce(force, op=dist.ReduceOp.SUM)
        return energy, force
