# Nephro Path - Automated Detection of Kidney Abnormalities from Whole Slide Images (WSI)

## Overview

Nephro Path is a deep learning-based academic project for automated classification of kidney biopsy Whole Slide Images using pretrained ResNet50 and weakly supervised Attention-Based Multiple Instance Learning (MIL).

The system classifies kidney biopsy slides into three categories:

- **HKD** — Hypertensive Kidney Disease
- **DKD** — Diabetic Kidney Disease
- **Non-CKD** — Non-Chronic Kidney Disease

## Project Workflow

Raw WSI → Preprocessing → Patch Extraction → ResNet50 Feature Extraction → MIL Model → Slide-Level Prediction

## Key Features

- Tissue segmentation and quality-controlled patch extraction
- Pretrained ResNet50 feature extraction
- 2048-dimensional patch embeddings
- Attention-based Multiple Instance Learning
- Instance-level dropout
- Learnable attention temperature
- Attention and mean pooling fusion
- Five-fold cross-validation
- Ensemble prediction
- Ablation study
- Attention heatmaps and Top-K patch visualization
- Interactive Gradio demonstration

## Reported Results

| Metric | Score |
|---|---:|
| Mean CV Balanced Accuracy | 82.51% |
| Test Accuracy | 93.85% |
| Test Balanced Accuracy | 93.94% |
| Macro Precision | 93.87% |
| Macro Recall | 93.94% |
| Macro F1-Score | 93.87% |

These results are from the original project experiments and have not been independently reproduced from this repository.

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- OpenCV
- OpenSlide
- HDF5
- Scikit-learn
- Matplotlib
- Gradio
- Google Colab

## Dataset

Kidney Precision Medicine Project (KPMP) kidney biopsy Whole Slide Images with slide-level labels.
Dataset files and patient-related information are not distributed through this repository.

## Disclaimer

This project is developed for academic and research purposes only. It is not a clinically validated diagnostic system.
