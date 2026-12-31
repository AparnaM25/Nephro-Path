# Nephro Path

**Automated Detection of Kidney Abnormalities from Whole Slide Images (WSI)**

Nephro Path is an academic computer vision project that classifies kidney biopsy whole slide images into hypertensive kidney disease (HKD), diabetic kidney disease (DKD), and Non-CKD. It uses pretrained ResNet50 patch embeddings and weakly supervised Attention-Based Multiple Instance Learning (MIL): only slide-level labels are needed for training.

## Architecture

```
Kidney biopsy WSI
    -> Tissue segmentation and patch extraction (original script needed)
    -> HDF5 RGB patches
    -> ResNet50 without final classifier (2048 features per patch)
    -> V6 MIL: Linear 2048 -> 256, ReLU, feature dropout 0.5
    -> Training-only 30% instance dropout
    -> Attention 256 -> 128 -> 1, temperature scaling, softmax
    -> 70% attention pooling + 30% mean pooling
    -> Layer normalization -> Linear 256 -> 3
    -> Slide-level prediction (HKD / DKD / Non-CKD)
```

The dataset uses slide-level labels (not patch annotations). Each slide is a bag of patch embeddings. Five-fold training, ensemble evaluation, controlled ablations, attention visualizations, and a local Gradio demo are included.

## Reported results

| Metric | Original presentation |
|---|---:|
| Mean CV balanced accuracy | 82.51% |
| Ensemble test balanced accuracy | 93.94% |
| Ensemble test accuracy | 93.85% |
| Macro F1-score | 93.87% |

These figures are **historical reported results**, not independently reproduced. The original split manifests and weights were not supplied; the potential historical development/test overlap has not been ruled out. See [results](results/README.md) for class-wise metrics and ablation results.

## Repository contents

| File or folder | Purpose |
|---|---|
| `preprocessing/` | Describes missing original final WSI preprocessing script |
| `feature_extraction.py` | Batched ResNet50 extraction from HDF5 patches |
| `mil_model_v6.py` | Original V6 architecture |
| `mil_dataset_v6.py` | Feature normalization and bag loading |
| `manifest.py`, `split_dataset.py` | Private manifests and train/test separation |
| `mil_train_5fold_v6.py` | Five-fold model training |
| `mil_test_ensemble_v6.py` | Ensemble metrics, confusion matrix and ROC |
| `mil_v6_ablation.py` | Full and component-removal experiments |
| `attention_heatmap.py` | Attention map, top 5%, and top-K patch images |
| `inference.py`, `mil_demo.py` | Model loading, ensemble inference and local UI |
| `notebooks/` | Portable Jupyter/Colab launch examples (cleared outputs) |
| `tests/` | Basic validation and model smoke tests |
| `CHANGES.md` | Differences from the original project code |

## Getting started

Use Python 3.10 or 3.11 and a compatible installation of PyTorch/Torchvision for your CPU/GPU. GPU recommended for feature extraction. From the repository root:

```bash
python -m venv .venv
# Activate the environment (Windows PowerShell: .venv\\Scripts\\Activate.ps1)
pip install -r requirements.txt
```

The first feature-extraction run needs access to download pretrained ImageNet weights. Dependency versions are provisional; full runtime compatibility has not yet been verified.

### 1. Prepare data privately

The project used the Kidney Precision Medicine Project (KPMP) kidney biopsy WSI dataset. Obtain authorized access directly and comply with the data-use terms. No dataset, BLOB images, feature bags, private labels, or trained weights are redistributed.

Suggested local layout (do not commit these files):

```text
data/
  patches/
    HKD/example.h5
    DKD/example.h5
    nonCKD/example.h5
  full_slide_labels.csv
  features/                       # generated
  manifests/                      # generated or supplied privately
checkpoints/                      # generated or supplied privately
```

Each HDF5 file needs a nonempty RGB `patches` dataset. See [preprocessing](preprocessing/README.md): the exact final WSI-to-patches source is still missing.

The CSV must have `slide_id,label` columns and may include `patient_id`. Use paths relative to the features folder including class subfolder. The example below is fictional, not actual labels:

```text
slide_id,label,patient_id
HKD/example.npy,0,example_patient_1
DKD/example.npy,1,example_patient_2
nonCKD/example.npy,2,example_patient_3
```

Label mapping: 0 = HKD, 1 = DKD, 2 = Non-CKD. Cross-check original label mapping before using historical weights. Use stable pseudonymous patient IDs locally to avoid patient leakage. A training run needs sufficient independent slides/patients of every class for five folds. The example CSV above demonstrates format only.

### 2. Extract ResNet50 features

```bash
python feature_extraction.py --dataset data/patches --output data/features
```

### 3. Create development and held-out test splits

Only use this for a **new experiment**. To recreate an old experiment, supply its verified original disjoint manifests instead.

```bash
python split_dataset.py --csv data/full_slide_labels.csv --output data/manifests
```

When patient IDs are provided, the split and cross-validation are group-aware. Without them, only slide-level separation can be checked; verify patient-level separation manually. Also check for duplicate scans/aliases, which cannot be identified reliably from paths alone.

### 4. Train, then evaluate

```bash
python mil_train_5fold_v6.py
python mil_test_ensemble_v6.py
```

Training writes five checkpoints (`mil_v6_fold0.pth` through `mil_v6_fold4.pth`) under `checkpoints/`. Validation and test sample up to 384 patches per slide deterministically; training uses random sampling. The test script saves aggregate metrics and figures under `results/generated/`. Test independence also depends on true provenance of any supplied checkpoints.

### 5. Ablation study

```bash
python mil_v6_ablation.py --variant all
```

Select one variant using `--variant no-fusion`, for example. The updated ablation runner uses matched training settings; its results may differ from the historical experiments.

### 6. Visualize attention (local only)

```bash
python attention_heatmap.py --h5 data/patches/HKD/example.h5 --npy data/features/HKD/example.npy
```

Requires matching patch order and coordinates. Visualizations use all patches and show ensemble-average attention, relative to that slide's other patches. For a single model, add `--fold 0`. The reconstructed patch view is not the original full-resolution WSI. Attention scores indicate model weighting, not proof that a region contains disease. A pathologist must validate medical significance.

### 7. Run the research demo

With the five checkpoints in `checkpoints/`:

```bash
python mil_demo.py
```

Open the local URL printed by Gradio. Upload a permitted NPY feature file with shape N × 2048 (not a raw WSI). This demo uses all patches, unlike the capped test evaluation protocol. Scores are model probabilities, not clinically calibrated confidence. Do not expose the app publicly with real data.

Run basic tests from the repository root with `python -m unittest discover -s tests`.

## Team

- Aparna Rajeev M
- Arathikrishna M
- Archana P
- Sijin NR

Government Engineering College, Sreekrishnapuram

Project guide: Prof. Sasinas Alias Haritha Z A

## Status and limitations

Academic/research prototype only; not clinically validated or intended for diagnosis. The final preprocessing implementation, original slide/patient separation, exact trained checkpoints, and reproduction of historical experiments are pending confirmation. The repository contains source code and a cleanup audit, not a trained model release. See [CHANGES.md](CHANGES.md).

Please obtain team permission before publishing or assigning a software license; no new license is assigned here.
