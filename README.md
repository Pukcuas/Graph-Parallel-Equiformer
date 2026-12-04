# Graph-Parallel Equiformer

Code for *Preserving Attention Normalization and Atomic Forces in Graph-Parallel Equiformer*, by Zhihao Wang, University of Science and Technology of China.

Each destination atom and all of its incoming edges belong to the same GPU. This keeps the full neighborhood in the attention softmax. After the embedding and each Transformer block, the ranks sum their owned feature rows. For MD17, each rank seeds its replicated energy with `1 / world_size` and sums the coordinate derivatives to recover atomic forces. The single-GPU, whole-structure DDP and graph-parallel paths share the original Equiformer backbone.

- The periodic energy model and graph collectives are in [experiments/oc20/exact_parallel.py](experiments/oc20/exact_parallel.py).
- The molecular attention and force backward pass are in [experiments/molecular/parallel.py](experiments/molecular/parallel.py).
- The equivariant layers are adapted from the [original Equiformer implementation](https://github.com/atomicarchitects/equiformer).

## Environment

The reported runs used Linux, NVIDIA RTX 4090 GPUs, Python 3.8.13, PyTorch 2.4.0 with CUDA 11.8 and e3nn 0.4.4. Run the following from the repository root on a Linux x86-64 machine with an NVIDIA driver and Git.

```bash
conda create -y -n graph-equiformer python=3.8.13 pip
conda activate graph-equiformer
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-deps --no-index \
    --find-links https://data.pyg.org/whl/torch-2.4.0+cu118.html \
    pyg_lib==0.4.0+pt24cu118 torch_scatter==2.1.2+pt24cu118 \
    torch_sparse==0.6.18+pt24cu118 torch_cluster==1.6.3+pt24cu118 \
    torch_spline_conv==1.2.2+pt24cu118
python -m pip install -r requirements.txt
python -m experiments.oc20.train --help
python -m experiments.molecular.train --help
```

The archived single-node benchmark used `OMP_NUM_THREADS=2`, `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1`. To reproduce that communication setup on eight RTX 4090s, export those values before starting the runs. The raw timings depend on the interconnect and host.

## Prepare data

Run the command for each task of interest. OC20 downloads the official IS2RE LMDB archive, checks its MD5, and extracts the 100k training split and four validation splits. QM9 builds the original one-hot caches with RDKit. MD17 downloads the original aspirin trajectory and verifies its SHA-256 before using its FP64 coordinates, energies and forces.

```bash
python -m experiments.oc20.prepare_data --data-dir data/oc20
python -m experiments.molecular.prepare --task qm9 --from-raw --source data/source --output data/molecular
python -m experiments.molecular.audit_identities --source data/source --data data/molecular
python -m experiments.molecular.prepare --task md17 --from-raw --source data/source --output data/molecular
```

QM9 splits the 130,831 characterized molecules with NumPy's `default_rng(1)`. Its training, validation and test sets contain 110,000, 10,000 and 10,831 molecules. The identity audit checks the raw record IDs against split membership. MD17 splits the 211,762 original aspirin frames with `default_rng(42)` into 950, 50 and 210,762 frames. Both use training labels to compute the mean and unbiased standard deviation. Packed arrays and per-file checksums are recorded under `data/molecular/<task>/`.

## Train and evaluate

`bash scripts/train.sh TASK MODE` runs one experiment. Choose `oc20`, `qm9` or `md17` and `single`, `ddp` or `graph`. Single uses one GPU. Both distributed modes use eight GPUs on one host. Every mode uses seed 42.

| Task | Precision | Epochs | Global batch | Microbatch single / DDP / graph | Evaluation batch single / DDP / graph |
| --- | --- | ---: | ---: | ---: | ---: |
| OC20 IS2RE 100k | FP32 | 20 | 32 | 2 / 2 / 16 | 2 / 2 / 16 |
| QM9 polarizability | FP64 | 300 | 128 | 32 / 32 / 32 | 32 / 32 / 32 |
| MD17 aspirin | FP64 | 1,500 | 8 | 8 / 8 / 8 | 32 / 32 / 32 |

```bash
bash scripts/train.sh oc20 single
bash scripts/train.sh qm9 ddp
bash scripts/train.sh md17 graph
```

The launcher accepts the trainer's options, including `--resume`. Each run writes its configuration, epoch metrics and checkpoints under `runs/<task>/<mode>/`. The full OC20 schedule evaluates the checkpoint with the lowest ID validation MAE on all four validation splits. The molecular trainers evaluate the validation-selected checkpoint on the held-out test set. To place the inputs or outputs elsewhere, set `EQUIFORMER_DATA` or `EQUIFORMER_RUNS`.

## Numerical checks

These eight-rank commands compare outputs, parameter gradients and optimizer updates with the single-GPU computation. The MD17 check also tests forces against the native model and a finite difference. Each command writes its report to JSON.

```bash
torchrun --standalone --nproc-per-node=8 -m experiments.oc20.verify \
    --profile paper --data-dir data/oc20 --output runs/verify_oc20.json
torchrun --standalone --nproc-per-node=8 -m experiments.molecular.verify \
    --profile paper --steps 3 --task qm9 --data data/molecular --output runs/verify_qm9.json
torchrun --standalone --nproc-per-node=8 -m experiments.molecular.verify \
    --profile paper --steps 3 --task md17 --data data/molecular --output runs/verify_md17.json
```

For the appendix's single-GPU precision benchmark, run `python -m experiments.molecular.benchmark --data data/molecular --output runs/precision.json`.

## Reference results

Values below are from the archived runs at the validation-selected checkpoint. OC20 reports ID validation MAE. QM9 and MD17 report held-out test MAE. The MD17 checkpoint was selected at epoch 2 in all three runs.

| Metric | Single | DDP | Graph |
| --- | ---: | ---: | ---: |
| OC20 relaxed energy (eV) | 0.583797 | 0.584352 | 0.584285 |
| QM9 polarizability (Bohr cubed) | 0.044652 | 0.043650 | 0.043529 |
| MD17 aspirin energy (kcal/mol) | 6.804176 | 6.804176 | 6.804176 |
| MD17 aspirin force (kcal/mol/angstrom) | 11.031692 | 11.031692 | 11.031692 |

The code is distributed under the MIT license. The original Equiformer copyright notice is retained in [LICENSE](LICENSE).
