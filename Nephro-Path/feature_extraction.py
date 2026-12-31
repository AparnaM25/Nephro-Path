"""Convert HDF5 RGB patches to ordered 2048-dimensional ResNet50 embeddings."""
import argparse
from pathlib import Path
import numpy as np


def extract_features(dataset, output, batch_size=32):
    import h5py
    import torch
    from torchvision import models, transforms
    from tqdm import tqdm

    dataset, output = Path(dataset), Path(output)
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    slides = sorted(dataset.rglob("*.h5"))
    if not slides:
        raise ValueError(f"No H5 files found under {dataset}.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Legacy pretrained=True selected ImageNet V1 weights.
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    model = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    for path in slides:
        target = output / path.relative_to(dataset).with_suffix(".npy")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            print(f"Skipping existing {target.name}")
            continue
        batches = []
        with h5py.File(path, "r") as hdf:
            patches = hdf["patches"]
            if patches.ndim != 4 or patches.shape[-1] != 3 or not len(patches):
                raise ValueError("Expected nonempty RGB patches shaped N x H x W x 3.")
            for i in tqdm(range(0, len(patches), batch_size), desc=path.name):
                imgs = torch.stack([transform(img) for img in patches[i:i+batch_size]]).to(device)
                with torch.inference_mode():
                    batches.append(model(imgs).flatten(1).cpu().numpy())
        # Retain patch order, needed for attention visualizations.
        np.save(target, np.concatenate(batches, axis=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="data/patches")
    p.add_argument("--output", default="data/features")
    p.add_argument("--batch-size", type=int, default=32)
    a = p.parse_args()
    extract_features(a.dataset, a.output, a.batch_size)


if __name__ == "__main__":
    main()
