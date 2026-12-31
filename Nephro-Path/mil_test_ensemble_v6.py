"""Evaluate 5 V6 checkpoints on a reviewed held-out test manifest."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, roc_curve, roc_auc_score, precision_score, recall_score, f1_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from manifest import read_manifest, check_separation, require_classes, CLASS_NAMES
from mil_dataset_v6 import KidneyFeatureBagsV6
from inference import load_models, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="data/manifests/test.csv")
    p.add_argument("--development-csv", default="data/manifests/development.csv")
    p.add_argument("--features", default="data/features")
    p.add_argument("--model-dir", default="checkpoints")
    p.add_argument("--output", default="results/generated")
    p.add_argument("--max-patches", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    df = read_manifest(a.csv)
    check_separation(read_manifest(a.development_csv), df)
    require_classes(df)
    dataset = KidneyFeatureBagsV6(df, a.features, a.max_patches, seed=a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(a.model_dir, device)
    labels, probs = [], []
    for features, label in DataLoader(dataset, batch_size=1):
        prob, _ = predict(models, features.squeeze(0).to(device))
        probs.append(prob)
        labels.append(label.item())
    labels, probs = np.asarray(labels), np.asarray(probs)
    preds = probs.argmax(axis=1)
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "balanced_accuracy": balanced_accuracy_score(labels, preds),
        "macro_precision": precision_score(labels, preds, average="macro", zero_division=0),
        "macro_recall": recall_score(labels, preds, average="macro", zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
    }
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    report = classification_report(labels, preds, labels=[0, 1, 2], target_names=CLASS_NAMES, digits=4, zero_division=0)
    print(report)
    print(metrics)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(confusion_matrix(labels, preds, labels=[0,1,2]), annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion Matrix")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, name in enumerate(CLASS_NAMES):
        binary = labels == i
        fpr, tpr, _ = roc_curve(binary, probs[:, i])
        auc = roc_auc_score(binary, probs[:, i])
        metrics[f"auc_{name}"] = auc
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC Curve (One-vs-Rest)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc_curve.png", dpi=200)
    plt.close(fig)
    (out / "metrics.json").write_text(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
