# From Pretext Tasks to Clinical Scores: Investigating Self-Supervised Representation Transfer for Fazekas Score Prediction

Code for the MIDL 2027 submission (under review) by Tasneem Nasser, Roberto Souza and Naser El-Sheimy (University of Calgary).

## Overview

Self-supervised learning (SSL) reduces reliance on labeled medical imaging data. We investigate domain-specific and general-purpose SSL pretraining for **periventricular white matter hyperintensity (PVWMH) Fazekas score prediction** (grades 0, 1, 2; grade 3 is absent from the normative cohort).

We use **SwinUNETR** adapted to image-level prediction through **multi-scale encoder feature aggregation**, and compare three pretext tasks against training from scratch under an identical downstream architecture and fine-tuning protocol:

| Initialization | Pretext task | Type |
|---|---|---|
| Scratch | none | baseline |
| Inpainting | reconstruct T1w + FLAIR from volumes with randomly placed cubic holes (coarse dropout); AlexNet perceptual loss | general-purpose |
| Brain age | voxel-level brain age regression with a masked MAE loss | domain-specific |
| Multitask | inpainting + voxel-level brain age with a shared encoder/decoder and two heads, `L = 100·L_rec + 1·L_age` | combined |

Across nine training-set sizes (15 to 182 subjects), with five independent runs per configuration, multitask pretraining consistently outperforms training from scratch in balanced accuracy, macro-F1 and quadratic weighted kappa (average absolute improvements of 8.30 pp, 10.54 pp and 0.182). It also outperforms single-task inpainting in balanced accuracy and macro-F1 for seven of the nine training-set sizes, and single-task voxel-level brain age prediction for all nine sizes in all three metrics.

All models take a **2-channel input (T1w + FLAIR)**. Each FLAIR image is rigidly registered to its T1w image with FreeSurfer's `mri_robust_register` beforehand (not part of this repository).

This work builds on our earlier studies of these pretext tasks for brain MR image segmentation:
* T. Nasser, R. Souza, N. El-Sheimy. *Investigating Voxel-Level Brain Age Prediction as a Pretext Task for Brain MRI Segmentation.* MICCAI 2025. doi:10.1007/978-3-032-05325-1_28
* T. Nasser, S. Schmid, R. Souza, N. El-Sheimy. *Combining General and Domain-Specific Pretext Tasks for Brain MR Image Segmentation.* arXiv:2609.30708, 2026.

## Repository layout

```
.
├── README.md
├── pyproject.toml            # uv project (Python >= 3.12)
├── uv.lock                   # exact, locked dependency versions
│
├── pretraining/              # Stage 1: self-supervised pretext tasks
│   ├── brain_age/            # voxel-level brain age prediction (MONAI SwinUNETR, 1 output channel)
│   │   ├── main.py           # entry point
│   │   ├── config.yaml
│   │   ├── load_data.py      # group-wise 70/20/10 split, stratified by dataset/sex/age
│   │   ├── transforms.py
│   │   ├── loss.py           # masked voxel-wise MAE
│   │   ├── train.py
│   │   ├── testfunction.py
│   │   ├── plot_age_distribution.py
│   │   ├── unet.py           # U-Net backbone for brain age (backbone comparison from our prior work)
│   │   └── unetr.py          # UNETR backbone for brain age (backbone comparison from our prior work)
│   ├── inpainting/           # image inpainting (MONAI SwinUNETR, 2 output channels)
│   │   ├── main.py
│   │   ├── config.yaml
│   │   ├── load_data.py
│   │   ├── transforms.py     # random 3D holes (RandCoarseDropoutd) on the input
│   │   ├── loss.py           # reconstruction + perceptual loss, SSIM/PSNR
│   │   ├── train.py
│   │   └── testfunction.py
│   └── multitask/            # inpainting + brain age with a shared encoder
│       ├── main.py
│       ├── config.yaml
│       ├── swinunetr.py      # SwinUNETR with two output heads (out_recon, out_age)
│       ├── load_data.py
│       ├── transforms.py
│       ├── loss.py
│       ├── train.py
│       └── testfunction.py
│
└── downstream/               # Stage 2: Fazekas classification (fine-tuning)
    ├── without_encoder10/    # MAIN MODEL (paper Table 3): encoder1-4, 1536 features -> 64 -> 3
    │   ├── main.py           # train + evaluate
    │   ├── test.py           # standalone test + Grad-CAM / Grad-CAM++ / Integrated Gradients
    │   └── config.yaml
    └── with_encoder10/       # ablation (paper Table 4): encoder1-4 + encoder10, 4608 features -> 64 -> 3
        ├── main.py
        ├── test.py
        └── config.yaml
```

Each folder is self-contained: its scripts import sibling modules (`from loss import ...`), so always run the entry script **by its path inside that folder** (see below). Do not mix files between folders, because several share a file name but differ in content.

### Downstream classifier

`SwinUNETRClassifier` wraps a MONAI `SwinUNETR` backbone. Feature maps from the encoder stages are each pooled to 2 × 2 × 2 with `AdaptiveAvgPool3d`, flattened, concatenated, and passed to `Linear → ReLU → Dropout → Linear(num_classes)`.

| Variant | Encoder stages used | Feature dim | Paper |
|---|---|---|---|
| `without_encoder10` | encoder1 (24 ch → 192), encoder2 (24 → 192), encoder3 (48 → 384), encoder4 (96 → 768) | 1536 | Table 3, main results |
| `with_encoder10` | the above + encoder10 (384 ch → 3072, bottleneck) | 4608 | Table 4 |

The architecture was chosen by saliency-guided exploration: a bottleneck-only head performed poorly; aggregating encoders 1–4 + 10 gave Grad-CAM activations that spread into the background; dropping encoder10 gave the best performance and is used for all representation-transfer experiments.

At warm start, the pretrained `swinViT` and `encoder1`–`encoder4` and `encoder10` weights are copied from the pretext checkpoint (keys with a `module.` or `backbone.` prefix are handled). Decoder and output layers are discarded, and the classification head is newly initialized.

## Setup (uv)

The environment is managed with [uv](https://docs.astral.sh/uv/). `uv.lock` pins the exact versions used (e.g. torch 2.10.0, MONAI 1.5.2, wandb 0.25.0).

```bash
# install uv once (if not available)
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/TasneemN/Investigating-Self-Supervised-Representation-Transfer-for-Fazekas-Score-Prediction.git
cd Investigating-Self-Supervised-Representation-Transfer-for-Fazekas-Score-Prediction

uv sync --locked        # creates .venv from uv.lock
```

All commands below are run with `uv run python ...` from the repository root, so they use this environment.

## Data

Inputs are skull-stripped T1w and FLAIR NIfTI volumes plus a binary brain mask per scan. Scripts read file paths from a CSV, so the images can live anywhere.

### Pretraining CSV (brain age, inpainting, multitask)

One row per scan. Columns:

| Column | Meaning |
|---|---|
| `SubjectID` | Subject ID. IDs like `NORM101A` / `NORM101B` (CNS) are grouped by base ID so repeat scans stay in the same split; purely numeric IDs are treated as the Neurocognitive dataset. Other ID formats raise an error in `multitask/load_data.py`. |
| `Age` | Chronological age in years. Subjects outside 20–80 are dropped. |
| `Sex` | `M` or `F` |
| `imgs` | Path to T1w NIfTI |
| `flair` | Path to FLAIR NIfTI |
| `mask` | Path to binary brain mask NIfTI |
| `noisyage` | Path to the voxel-wise age map used as the training target (brain age, multitask) |
| `nonnoisyage` | Path to the voxel-wise age map used for validation/test (brain age, multitask) |

The split is made at the subject level (all longitudinal CNS scans of one subject stay in one split), about 70 / 20 / 10, stratified by dataset, sex and age group, with `random_state=42`. The split CSVs are written into the run directory. In the paper this gives:

| Split | CNS scans | Neurocognitive scans | Total scans | Subjects |
|---|---|---|---|---|
| Train | 229 | 157 | 386 | 281 |
| Validation | 62 | 45 | 107 | 81 |
| Test | 32 | 22 | 54 | 41 |
| Total | 323 | 224 | 547 | 403 |

Datasets: Calgary Normative Study (CNS) and the Neurocognitive Aging data release; only scans with paired T1w and FLAIR are used. Pretraining and downstream subjects do not overlap.

**Voxel-wise age maps.** The target is the subject's chronological age assigned to every voxel inside the brain mask. For training maps (`noisyage`), uniform noise in [−2, 2] years is added independently per voxel; the maps are generated once, kept fixed, and shared between brain-age and multitask pretraining. Validation/test maps (`nonnoisyage`) have no noise.

### Downstream (Fazekas) CSV

One row per subject (duplicate `SubjectID`s raise an error). Columns:

| Column | Meaning |
|---|---|
| `SubjectID` | Subject ID |
| `PVWMH_original` | Periventricular Fazekas score: `0`, `1` or `2` |
| `t1w` | Path to T1w NIfTI |
| `flair` | Path to FLAIR NIfTI |
| `mask` | Path to binary brain mask NIfTI (used to crop 192³ around the brain) |

Rows with missing files are excluded and reported. The paper uses 237 CNS subjects (93 / 110 / 34 with grade 0 / 1 / 2). The split is:

* **Fixed validation and test sets per class** (`val_samples_class{0,1,2}`, `test_samples_class{0,1,2}` in the config; default 10/10/10 and 10/10/5), identical for all runs with the same seed and CSV.
* **Nested training subsets**: the remaining subjects are shuffled per class, taken class-balanced first and then in proportion to the remaining class distribution, and the first `train_samples_total` are used. So a smaller training set is always a subset of a larger one. `train_samples_total: null` uses all remaining subjects (182 in the paper).

| `train_samples_total` | 15 | 30 | 45 | 57 | 75 | 100 | 125 | 150 | 182 |
|---|---|---|---|---|---|---|---|---|---|
| Grade 0 | 5 | 10 | 15 | 19 | 27 | 38 | 48 | 59 | 73 |
| Grade 1 | 5 | 10 | 15 | 19 | 29 | 43 | 58 | 72 | 90 |
| Grade 2 | 5 | 10 | 15 | 19 | 19 | 19 | 19 | 19 | 19 |

## Configuration: what to edit

All personal cluster paths have been replaced with placeholders. Before running, edit:

| File | Key | Set to |
|---|---|---|
| `pretraining/*/config.yaml` | `data.full_data` (inpainting, multitask) / `data.matched_csv_path` (brain age) | your pretraining CSV |
| `pretraining/*/config.yaml` | `run.directory_name` | output folder name (relative to where you launch) |
| `pretraining/brain_age/unet.py`, `unetr.py` | CSV path in the `load_data(...)` call | your pretraining CSV (these scripts have no config file) |
| `downstream/*/config*.yaml` | `data.data_root` + `data.matched_csv_name` | folder holding the Fazekas CSV, and its file name |
| `downstream/*/config*.yaml` | `warm_start.do_warm_start`, `warm_start.ckpt` | `false` / `null` for scratch, or the pretext checkpoint (see below) |
| `downstream/*/config*.yaml` | `data.train_samples_total` | training-set size (the paper sweeps nine sizes from 15 to 182) |
| `downstream/*/config*.yaml` | `run.seed`, `run.directory_name`, `wandb.project` | one run per seed/size/initialization |
| `downstream/without_encoder10/config.yaml` | `run.root_dir` | parent folder of the downstream run directories, used by `test.py` to find `best_model.pth` |

Weights & Biases runs in `offline` mode by default (`wandb.mode`). Sync later with `wandb sync`, or set `wandb.enabled: false` in downstream configs.

## Running

### 1. Pretraining (pretext tasks)

```bash
uv run python pretraining/brain_age/main.py  --config pretraining/brain_age/config.yaml
uv run python pretraining/inpainting/main.py --config pretraining/inpainting/config.yaml
uv run python pretraining/multitask/main.py  --config pretraining/multitask/config.yaml
```

Settings used in the paper (already in the configs): padding to at least 256³ and random 192³ crops for training, sliding-window inference with 192³ patches at test time, up to 1000 epochs, Adam with lr 1e-3 and weight decay 1e-4, StepLR with gamma 0.8 every 70 epochs (inpainting), 0.6 every 150 (brain age) and 0.8 every 150 (multitask).

Each run trains, keeps the best checkpoint on the validation set, then evaluates on its test split. Training resumes from `last_model.pt` if one exists in the run directory.

Brain age with the U-Net / UNETR backbones used to select SwinUNETR in our prior work (not needed to reproduce this paper):

```bash
uv run python pretraining/brain_age/unet.py
uv run python pretraining/brain_age/unetr.py
```

### 2. Downstream fine-tuning (Fazekas classification)

**Prepare the pretext checkpoint.** Pretraining saves `<run.directory_name>/best_model.pt`. Copy it to `checkpoint/best_model.pth` inside a folder per pretext task (this is the layout used for the paper and in the example configs):

```bash
mkdir -p /path/to/pretraining_runs/swinunetr_multitask_TFfazekas/checkpoint
cp swinunetr_multitask_TFfazekas/best_model.pt \
   /path/to/pretraining_runs/swinunetr_multitask_TFfazekas/checkpoint/best_model.pth
# same for swinunetr_brain_agefazekasFT and inpainting_model70_3TFfazekas
```

Only the file name changes; the contents are the same. Then point `warm_start.ckpt` at it:

```yaml
warm_start:
  do_warm_start: true
  ckpt: "/path/to/pretraining_runs/swinunetr_multitask_TFfazekas/checkpoint/best_model.pth"
```

For training from scratch:

```yaml
warm_start:
  do_warm_start: false
  ckpt: null
```

> **Important:** if `do_warm_start: true` but the checkpoint path does not exist, `main.py` only prints a warning and **trains from scratch**. Check the `[Warm Start] ... encoder tensors loaded` line in the log.

Train and evaluate (variant without encoder10, as used for `config.yaml`):

```bash
cd /path/to/downstream_runs      # run.directory_name is created relative to the current folder
uv run python /path/to/repo/downstream/without_encoder10/main.py --config /path/to/repo/downstream/without_encoder10/config.yaml
uv run python /path/to/repo/downstream/without_encoder10/test.py --config /path/to/repo/downstream/without_encoder10/config.yaml
```

Variant with encoder10:

```bash
uv run python /path/to/repo/downstream/with_encoder10/main.py --config /path/to/repo/downstream/with_encoder10/config.yaml
uv run python /path/to/repo/downstream/with_encoder10/test.py --config /path/to/repo/downstream/with_encoder10/config.yaml
```

`test.py` options (all also settable under `explainability:` in the YAML):

```
--checkpoint PATH          override the fine-tuned checkpoint (default: <run dir>/best_model.pth)
--output DIR               override output folder (default: <run dir>/saliency_inferer_test)
--cam-methods GradCAM GradCAMpp
--cam-weights w1 w2 w3 w4  (4 weights without encoder10, 5 with encoder10)
--target predicted|true    class used for the attribution maps
--ig-steps N | --skip-ig   Integrated Gradients steps, or disable IG
--axial-axis {0,1,2} --axial-step N
```

Settings used in the paper: 192³ crop around the brain mask (keeps as much brain as possible, not only the periventricular region), 300 epochs (no early stopping), Adam with lr 1e-4 and weight decay 1e-4, StepLR with gamma 0.6 every 60 epochs, batch size 2 (no gradient accumulation; see note below), dropout 0.6 in the head (hidden size 64), cross-entropy loss. The whole network (encoder + head) is fine-tuned in every setting. `DataParallel` is used when more than one GPU is visible. The best checkpoint is selected by validation QWK.

> **Note on batch size.** The reported results were trained with an effective batch size of 2: `train()` supports gradient accumulation, but `main.py` does not pass the config's `gradient:` section to it, so `effective_batch_size: 8` in the YAML is not used (the log shows `[GradAccum] physical_bs=2 | accum_steps=1 | effective_bs≈2`). The code is kept as run, so it reproduces the reported numbers.

**Reproducing the paper grid.** For each of the 9 values of `train_samples_total` and each of the 4 initializations (scratch, inpainting, brain age, multitask), run `main.py` + `test.py` 5 times with a different `run.directory_name` each time. `run.seed` only fixes the data split, so the 5 runs share the same train/val/test subjects and differ in network initialization and training randomness.

## Running on Nibi (Digital Research Alliance of Canada)

The experiments were run on the [Nibi](https://docs.alliancecan.ca/wiki/Nibi/en) cluster with SLURM. A minimal job script (adjust account, time and resources to your allocation):

```bash
#!/bin/bash
#SBATCH --account=def-<PI>
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out

cd /path/to/repo
export WANDB_MODE=offline
export TORCH_HOME=/path/to/torch_cache   # pretrained AlexNet weights for the perceptual loss

uv run python downstream/without_encoder10/main.py --config downstream/without_encoder10/config.yaml
uv run python downstream/without_encoder10/test.py --config downstream/without_encoder10/config.yaml
```

Compute nodes usually have no internet access. Run `uv sync --locked` on a login node first, and for inpainting/multitask download the perceptual-loss weights once on a login node (for example by running the first iteration there, or by populating `TORCH_HOME`) so the job finds them in the cache.

## Outputs

**Pretraining** (`<run.directory_name>/`)
* `best_model.pt`, `last_model.pt`: checkpoints (model, optimizer, scheduler, epoch)
* `train_set.csv`, `val_set.csv`, `test_set.csv`: the split used
* `training/` (inpainting): sample reconstructions saved during training (NIfTI)
* `test_results/` (brain age, inpainting) or `test_results_inpainting/` + `test_results_age/` (multitask): predicted age maps / reconstructions as NIfTI, plus metrics (MAE for age; SSIM, PSNR for inpainting)
* brain age: age distribution plots per split

**Downstream training** (`<run.directory_name>/`)
* `best_model.pth` (best validation QWK), `last_model.pth` (used to resume)
* `train_set.csv`, `val_set.csv`, `test_set.csv`
* `training/`: training-time outputs

**Downstream test** (`<run dir>/saliency_inferer_test/<CAM method>/`)
* `test_metrics.json`: n, accuracy, balanced accuracy, macro-F1, QWK, MAE, confusion matrix
* `test_predictions.csv`: per subject true label, prediction, class probabilities
* per-subject Grad-CAM maps for each encoder stage and a combined map (NIfTI + FLAIR overlay PNG)
* Integrated Gradients for T1w and FLAIR (signed NIfTI + magnitude overlay)
* `axial_galleries/`, `cropped_inputs/`, `split_metadata/`

## Citation

```bibtex
@inproceedings{nasser2027fazekas,
  title     = {From Pretext Tasks to Clinical Scores: Investigating Self-Supervised Representation Transfer for Fazekas Score Prediction},
  author    = {Nasser, Tasneem and Souza, Roberto and El-Sheimy, Naser},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {Under review}
}
```

## Acknowledgments

Supported by the Canada Research Chairs Program. Computations were run on infrastructure of the Digital Research Alliance of Canada.
