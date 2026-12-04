import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from nets.graph_attention_transformer_oc20 import GraphAttentionTransformerOC20
from .exact_parallel import ExactOC20


MEAN = -1.525913953781128
STD = 2.279365062713623


def initialize(seed):
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        from datetime import timedelta
        dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    return rank, world, torch.device("cuda", local_rank)


def model_configuration(profile):
    base = Path(__file__).resolve().parents[2]
    path = base / "oc20/configs/is2re/100k/graph_attention_transformer/l1_256_nonlinear_g@2_local.yml"
    config = yaml.safe_load(path.read_text())["model"]
    config.pop("name")
    config["otf_graph"] = False  # CPU-built full periodic graph is identical in all modes.
    if profile == "tiny":
        config.update(
            irreps_node_embedding="16x0e+8x1e", irreps_feature="32x0e",
            irreps_head="4x0e+2x1e", irreps_pre_attn="16x0e+8x1e",
            irreps_mlp_mid="32x0e+16x1e", num_heads=2, num_layers=3,
            number_of_basis=16, fc_neurons=[16, 16],
        )
    return config


def make_model(profile, device, graph_parallel=False, dropout=None):
    config = model_configuration(profile)
    if dropout is not None:
        config["alpha_drop"] = dropout
    base = GraphAttentionTransformerOC20(None, None, 1, **config)
    return ExactOC20(base, graph_parallel=graph_parallel).to(device)


def make_optimizer(model, lr, weight_decay):
    skip = model.model.no_weight_decay()
    decay, no_decay = [], []
    for name, parameter in model.model.named_parameters():
        if not parameter.requires_grad:
            continue
        if (name.endswith((".bias", ".affine_weight", ".affine_bias", ".mean_shift"))
                or "bias." in name or any(name.endswith(key) for key in skip)):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW([
        {"params": no_decay, "weight_decay": 0.0},
        {"params": decay, "weight_decay": weight_decay},
    # Apply the same epsilon in every mode. The original 1e-8 epsilon can turn
    # harmless FP32 cancellation in near-zero equivariant gradients into a
    # substantial fraction of an Adam step; 1e-6 avoids that amplification.
    ], lr=lr, eps=1e-6)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def locate_data(data_dir):
    data_dir = Path(data_dir)
    manifest = data_dir / "data_manifest.json"
    if not manifest.exists():
        raise FileNotFoundError("Verified official IS2RE data is not ready: " + str(manifest))
    files = [Path(p) for p in json.loads(manifest.read_text())["files"] if p.endswith(".lmdb")]
    train = [p for p in files if "100k" in str(p).lower() and "train" in str(p).lower()]
    validations = {split: [p for p in files if split in str(p).lower()]
                   for split in ["val_id", "val_ood_ads", "val_ood_cat", "val_ood_both"]}
    if not train or not validations["val_id"]:
        raise FileNotFoundError("100k training or ID validation split missing from archive")
    return train[0], {k: v[0] for k, v in validations.items() if v}
