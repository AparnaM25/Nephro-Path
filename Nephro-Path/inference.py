"""Shared V6 checkpoint loading and ensemble inference."""
from pathlib import Path
import numpy as np
import torch
from mil_model_v6 import KidneyMILModelV6


def load_models(model_dir, device, folds=range(5)):
    paths = [Path(model_dir) / f"mil_v6_fold{i}.pth" for i in folds]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing required checkpoints: " + ", ".join(missing))
    models = []
    for path in paths:
        model = KidneyMILModelV6().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model.eval())
    return models


@torch.inference_mode()
def predict(models, features):
    """Return averaged class probabilities and normalized attention weights."""
    probs, attention = [], []
    for model in models:
        logits, a = model(features)
        probs.append(torch.softmax(logits, dim=1).cpu().numpy()[0])
        attention.append(a[:, 0].cpu().numpy())
    return np.mean(probs, axis=0), np.mean(attention, axis=0)
