"""Load slide-level bags of ResNet50 features."""
from pathlib import Path
import torch
import numpy as np
from manifest import feature_key


def load_features(path):
    values = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if values.ndim != 2 or values.shape[1] != 2048 or not len(values):
        raise ValueError("Expected a nonempty N x 2048 feature array.")
    if not np.isfinite(values).all():
        raise ValueError("Features contain NaN or infinity.")
    return values


def normalize_features(features):
    return (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-6)


class KidneyFeatureBagsV6(torch.utils.data.Dataset):
    def __init__(self, dataframe, feature_root, max_patches=384, training=False, seed=42):
        self.data = dataframe.reset_index(drop=True)
        self.feature_root = Path(feature_root)
        self.max_patches = max_patches
        self.training = training
        self.seed = seed
        if max_patches is not None and max_patches < 1:
            raise ValueError("max_patches must be positive or None.")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        features = normalize_features(load_features(self.feature_root / feature_key(row.slide_id)))
        if self.max_patches is not None and len(features) > self.max_patches:
            rng = np.random if self.training else np.random.default_rng(self.seed + idx)
            indices = rng.choice(len(features), self.max_patches, replace=False)
            features = features[indices]
        return torch.tensor(features, dtype=torch.float32), torch.tensor(int(row.label), dtype=torch.long)
