"""Shared, explicitly recorded QM9-alpha / MD17-aspirin comparison settings."""
import hashlib
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist


SETTINGS = {
    "qm9": dict(target="alpha", epochs=300, batch_size=128, lr=5e-4,
                min_lr=1e-6, warmup_epochs=5, warmup_lr=1e-6,
                weight_decay=5e-3, dropout=0.2, num_basis=128,
                unit="a0^3", force_unit=None, energy_weight=1.0, force_weight=0.0),
    "md17": dict(target="aspirin", epochs=1500, batch_size=8, lr=5e-4,
                 min_lr=1e-6, warmup_epochs=10, warmup_lr=1e-6,
                 weight_decay=1e-6, dropout=0.0, num_basis=32,
                 unit="kcal/mol", force_unit="kcal/mol/angstrom",
                 energy_weight=1.0, force_weight=80.0),
}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def initialize(seed):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(minutes=40))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
    return rank, world, torch.device("cuda", local)


def make_model(task, dtype, graph_parallel=False, tiny=False, deterministic=True):
    from nets import model_entrypoint
    from nets.graph_attention_transformer import GraphAttentionTransformer
    from nets.graph_attention_transformer_md17 import GraphAttentionTransformerMD17
    from .parallel import MolecularParallel, install_deterministic_reductions
    if deterministic:
        install_deterministic_reductions()
    if tiny:
        cls = GraphAttentionTransformer if task == "qm9" else GraphAttentionTransformerMD17
        base = cls(irreps_in="5x0e" if task == "qm9" else "64x0e",
                   irreps_node_embedding="16x0e+8x1e+4x2e", num_layers=3,
                   irreps_feature="32x0e", irreps_head="4x0e+2x1e+1x2e", num_heads=2,
                   irreps_mlp_mid="32x0e+16x1e+8x2e", number_of_basis=16, fc_neurons=[16, 16],
                   basis_type="gaussian" if task == "qm9" else "exp",
                   nonlinear_message=True, alpha_drop=SETTINGS[task]["dropout"],
                   norm_layer="layer")
    else:
        name = ("graph_attention_transformer_nonlinear_l2" if task == "qm9"
                else "graph_attention_transformer_nonlinear_exp_l2_md17")
        base = model_entrypoint(name)(irreps_in="5x0e" if task == "qm9" else "64x0e",
                                      radius=5.0, num_basis=SETTINGS[task]["num_basis"])
    # Upstream NodeEmbeddingNetwork explicitly creates float32 one-hot inputs.
    # Adapt only that linear input so both its native and partitioned paths
    # support the selected parameter precision, with no state-dict changes.
    base.atom_embed.atom_type_lin.register_forward_pre_hook(embedding_dtype)
    return MolecularParallel(base, task, graph_parallel).to(dtype=getattr(torch, dtype))


def embedding_dtype(module, inputs):
    return (inputs[0].to(dtype=module.tp.weight.dtype), *inputs[1:])


def state_digest(model):
    result = hashlib.sha256()
    for name, value in model.state_dict().items():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def source_digest():
    project = Path(__file__).resolve().parents[2]
    paths = sorted((project / "nets").glob("*.py")) + [
        project / "experiments/oc20/exact_parallel.py"] + [
        project / "experiments/molecular" / (name + ".py")
        for name in ("common", "data", "parallel", "train", "verify")]
    result = hashlib.sha256()
    for path in paths:
        result.update(str(path.relative_to(project)).encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def make_optimizer(model, task, epsilon=1e-8):
    settings = SETTINGS[task]
    skip = model.model.no_weight_decay()
    decay, no_decay = [], []
    for name, parameter in model.model.named_parameters():
        (no_decay if name in skip or name.endswith(".bias") else decay).append(parameter)
    return torch.optim.AdamW([{"params": decay, "weight_decay": settings["weight_decay"]},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=settings["lr"], eps=epsilon)


def learning_rate(epoch, epochs, task):
    settings = SETTINGS[task]
    warmup = min(settings["warmup_epochs"], max(epochs - 1, 1))
    if epoch < warmup:
        return settings["warmup_lr"] + (settings["lr"] - settings["warmup_lr"]) * epoch / warmup
    progress = min((epoch - warmup) / max(epochs - warmup - 1, 1), 1.0)
    return settings["min_lr"] + (settings["lr"] - settings["min_lr"]) * (1 + math.cos(math.pi * progress)) / 2
