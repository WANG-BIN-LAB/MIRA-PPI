# MIRA-PPI

**Multiscale local representations for direct prediction of protein interaction types**

[Setup](#getting-started) · [Data](#data) · [Run a benchmark](#run-a-benchmark) · [Results](#results) · [Source acknowledgments](NOTICE.md)

MIRA-PPI predicts which of seven interaction types apply to an annotated pair of human proteins. It summarizes each protein independently from sequence, structure and functional features, then combines the two summaries for multi-label classification. Prediction requires no message passing over the target protein–protein interaction (PPI) network.

> **Scope.** Every benchmark pair has at least one annotated interaction. The reported results measure interaction typing. They do not establish whether two arbitrary proteins interact.

![MIRA-PPI architecture showing the two protein branches, multiscale windows, gated residue attention and weighted readout](assets/pair_architecture_v4.png)

## How it works

1. **Multi-scale motif encoding (MSM).** For each protein, pool residue features in overlapping windows at three resolutions (2, 4 and 8 windows). Add a learned embedding for each scale and retain a global mean. This yields 14 local tokens and one global token per protein. A token represents a candidate region, which may span several functional sites or none.
2. **Gated motif–residue cross-attention (G-MRCA).** Each local token queries all valid residues of the same protein. A learned scalar gate starts at zero and controls the residual update. The global token bypasses this step.
3. **Residual importance readout (RIR).** Refine all 15 tokens through a residual bottleneck and learn an importance weight for each token. Pool the weighted tokens into one vector per protein.

The classifier concatenates the two vectors and emits seven logits. Each logit has its own sigmoid. The input branches have separate projections and readouts, so preserve the benchmark's canonical pair order.

## Results

Test **Micro-F1 (%)**, mean ± sample standard deviation across seeds 1111, 2222 and 3333. Each column uses the full test partition. These scores use the common strict decision rule described below.

| Dataset | Random | BFS | DFS |
|:---|---:|---:|---:|
| SHS27k | 85.16 ± 0.26 | 62.88 ± 2.79 | 61.56 ± 1.36 |
| SHS148k | 90.88 ± 0.04 | 67.08 ± 0.39 | 72.61 ± 0.70 |

The equally weighted mean across the six settings is **73.36%**. Among nine evaluated methods, MIRA-PPI ranked first on SHS27k Random and all three SHS148k splits, second on SHS27k BFS and third on SHS27k DFS.

## Getting started

Run commands from the repository root on Linux x86-64. Use a Python 3.10 environment and a CUDA 12.1 compatible NVIDIA setup for the full benchmark. The code uses PyTorch 2.1.2 and DGL 1.1.3. The unit tests use synthetic inputs and can run with GPUs hidden.

### Environment

```bash
conda env create -f environment.yml
conda activate mira-ppi
source setup_runtime.sh
python -c "import torch, dgl, lmdb; print(torch.__version__, dgl.__version__, torch.cuda.is_available())"
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
```

Source `setup_runtime.sh` in each new shell after activating the environment. It adds the environment's NVIDIA libraries to the dynamic library search path for DGL. The unit tests check module composition, initialization, gradient flow, the graph-to-logit path, pair construction and split validation.

## Data

Use the [processed multimodal SHS release](https://huggingface.co/datasets/yzf1102/MMM-PPI). Place the extracted dataset directories directly under `data/`. Retain the supplied split files and pair ordering together. A raw sequence file alone does not provide the residue graphs required by the model.

| Dataset | Dictionary IDs | IDs in pairs | Unordered pairs | Pair–type annotations | Pairs with multiple types |
|:---|---:|---:|---:|---:|---:|
| SHS27k | 1,663 | 1,656 | 7,401 | 16,912 | 59.91% |
| SHS148k | 5,082 | 5,070 | 43,397 | 99,782 | 62.76% |

The loader uses the following layout for SHS27k. Use the same naming pattern with `SHS148k` for the larger dataset. The tree shows the cached graph path for all three modalities.

```text
data/
├── SHS27k/
│   ├── protein.SHS27k.sequences.dictionary.csv
│   ├── protein.actions.SHS27k.txt
│   ├── SHS27k_random.json
│   ├── SHS27k_bfs.json
│   ├── SHS27k_dfs.json
│   └── SHS27k_protein_amino_graphs_all_lmdb/
└── SHS148k/
```

If the graph cache is missing, place the three node tensors (`amino_protein_{seq,struct,func}.nodes.<dataset>.pt`) and the two edge arrays (`amino_protein.{rball,knn}.edges.<dataset>.npy`) in the corresponding dataset directory. Replace `<dataset>` with the dataset name. Build each missing cache once:

```bash
python run.py prepare --dataset SHS27k
python run.py prepare --dataset SHS148k
```

Skip preparation when the corresponding LMDB directory already exists. Graph construction can require substantial host memory and disk space. Use trusted datasets and checkpoints only. The graph loader reads Python pickles.

### Pair construction and label order

The processed dictionaries omit 27 and 107 identifiers relative to the [earlier GNN-PPI release](https://github.com/lvguofeng/GNN_PPI/tree/main/data). Keeping rows whose two endpoints occur in the corresponding processed dictionary reproduces the action records used here. Some retained identifiers have different sequences across releases. Use the processed dictionaries with their corresponding features.

The loader maps identifiers to dictionary row indices, sorts each pair by identifier and merges repeated interaction modes into a seven-bit vector. Pair indices follow the first occurrence of each unordered pair. Reordering the pairs independently of the split files changes the evaluation.

| Output index | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|:---|:---|:---|:---|:---|:---|:---|:---|
| Mode | reaction | binding | ptmod | activation | inhibition | catalysis | expression |

`ptmod` denotes post-translational modification. A zero indicates that the benchmark does not contain that annotation for the pair.

### Fixed partitions

| Dataset | Split | Train | Validation | Test |
|:---|:---|---:|---:|---:|
| SHS27k | Random | 4,440 | 1,480 | 1,481 |
| SHS27k | BFS | 4,427 | 1,480 | 1,494 |
| SHS27k | DFS | 4,427 | 1,480 | 1,494 |
| SHS148k | Random | 26,038 | 8,679 | 8,680 |
| SHS148k | BFS | 26,000 | 8,679 | 8,718 |
| SHS148k | DFS | 26,018 | 8,679 | 8,700 |

Breadth-first search (BFS) and depth-first search (DFS) use the interaction graph to construct the partitions. Every BFS and DFS test pair contains at least one protein identifier absent from training. The splits do not enforce sequence-homology separation.

## Run a benchmark

Check a validation batch, train one model and evaluate its best checkpoint:

```bash
python run.py check --dataset SHS27k --split random
CUDA_VISIBLE_DEVICES=0 python run.py train --dataset SHS27k --split random --seed 1111
CUDA_VISIBLE_DEVICES=0 python run.py test --dataset SHS27k --split random --seed 1111
```

Set `CUDA_VISIBLE_DEVICES` to your device. Choose `SHS27k` or `SHS148k`, one of `random`, `bfs`, `dfs`, and a seed. To reproduce the complete design, run all six configurations with each of the three seeds. Set `--threads` to control PyTorch CPU threads (default 2). Use `--data` for an alternative prepared data directory and `--output` for a different run root.

To resume after an interrupted epoch, repeat the training command with `--resume`. The runner loads the last complete epoch, including optimizer, scheduler and random number states. Keep the same data, configuration and device setup.

| File under `runs/SHS27k/random/seed1111/` | Contents |
|:---|:---|
| `best.pt` | Parameters selected on validation Micro-F1 |
| `last.pt` | Training state for resuming at an epoch boundary |
| `test_predictions.npz` | Logits (`scores`), labels, pair indices, predicted bits, label names, selected epoch and Micro-F1 as a fraction |

## Training and evaluation

The task network starts from scratch using precomputed input features. Checkpoints are selected by validation Micro-F1, retaining the later epoch on ties. AdamW minimizes binary cross-entropy with logits. ReduceLROnPlateau monitors mean training loss (factor 0.8, patience 5, minimum learning rate 0.000005). The full benchmark comprises two datasets, three fixed splits and three training seeds per split.

| Setting | Value |
|:---|:---|
| Maximum epochs / early-stopping patience | 50 / 12 |
| Batch size | 64 |
| Learning rate / weight decay | 0.0005 / 0.005 |
| Window counts / nominal overlap | 2, 4, 8 / 0.5 |
| Attention dimension / heads / dropout | 8 / 2 / 0.4 |
| Readout bottleneck width / dropout | 12 / 0.4 |
| Classification dropout | 0.5 |

For the reported test scores, apply `logit > 0` to saved logits. A logit of exactly zero is negative. Applying the rule directly avoids rounding very small positive logits to a sigmoid probability of 0.5 in reduced precision. Pool counts over all seven labels and all test pairs **within each seed**, then average the three seed scores.

```python
import numpy as np

def micro_f1_percent(logits, labels):
    """Compute one seed's test Micro-F1 from aligned (N, 7) arrays."""
    logits, labels = np.asarray(logits), np.asarray(labels)
    if logits.ndim != 2 or logits.shape[1] != 7 or logits.shape != labels.shape:
        raise ValueError("Expected aligned (N, 7) arrays")
    if not np.isfinite(logits).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected finite logits and binary labels")
    pred = logits > 0
    truth = labels.astype(bool)
    tp = np.count_nonzero(pred & truth)
    denom = np.count_nonzero(pred) + np.count_nonzero(truth)
    return 200.0 * tp / denom if denom else 0.0
```

For three scores in percent, report `np.mean(scores)` and `np.std(scores, ddof=1)`. The manuscript's supplementary analyses include Macro-F1, mean average precision, per-label scores and a comparison restricted to test pairs with GeOKG embeddings for both endpoints.

## Code guide

| File | Role |
|:---|:---|
| `joint_msm_own_refinement.py` | Defines `JointEncoder` and the `joint_model(config)` factory |
| `components.py` | Multiscale pooling, own-residue attention and refinement readout |
| `Classifier_model.py` | Residue graph encoders and pair classifier |
| `dataloader.py` | Graph cache construction, pair labels and fixed partitions |
| `utils.py` | Graph batching, random states and validation scoring |
| `configs/` | Six dataset and split configurations |
| `run.py` | Standalone preparation, checking, training and testing |
| `tests/` | CPU-compatible unit tests |

## Reproduction status

The results above come from the original research runs. This distribution uses a standalone runner with the original per-split model settings and no cluster scheduler. Six tests passed in the research environment, including a one-epoch run on synthetic graphs with checkpoint reload and prediction export. Validation batches were checked on both SHS datasets. A clean environment installation and a full retraining of all 18 runs with this runner have not been verified. No pretrained task weights or downstream PPI-network model are required.

## Acknowledgments

MIRA-PPI uses the multimodal residue encoders, pair classification components and processed SHS data from [MMM-PPI](https://github.com/yzf-code/MMM-PPI) ([Yang et al., ICML 2026](https://proceedings.mlr.press/v306/yang26j.html)). The benchmark and graph-based partitioning protocol are described in [GNN-PPI](https://www.ijcai.org/proceedings/2021/0506.pdf) ([source code](https://github.com/lvguofeng/GNN_PPI)). Please cite the relevant original work when using these resources.
