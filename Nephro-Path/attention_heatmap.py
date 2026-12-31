"""Generate an attention overlay and top-K patches from matching H5 and NPY files.

Uses all patches in original order. This is an interpretability view, not proof
of pathology or the same sampled inference protocol used by ensemble testing.
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import h5py
from PIL import Image, ImageDraw
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from manifest import CLASS_NAMES
from mil_dataset_v6 import load_features, normalize_features
from inference import predict, load_models


def visualize(h5_path, npy_path, model_dir, output, top_k=10, folds=range(5), display_size=1500):
    if top_k < 1 or display_size < 1:
        raise ValueError("top_k and display_size must be positive.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    features = normalize_features(load_features(npy_path))
    models = load_models(model_dir, device, folds)
    probs, weights = predict(models, torch.tensor(features, dtype=torch.float32, device=device))
    order = np.argsort(-weights)
    selected = set(order[:max(1, int(np.ceil(len(weights)*0.05)))])
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    pred = int(np.argmax(probs))
    with h5py.File(h5_path, "r") as f:
        patches = f["patches"]
        coords = f["coords"][:]
        if len(patches) != len(weights) or coords.shape != (len(weights), 2):
            raise ValueError("H5 patches, coordinates and NPY features must match in count and order.")
        if patches.ndim != 4 or patches.shape[-1] != 3 or (coords < 0).any():
            raise ValueError("Expected RGB patches and nonnegative x,y coordinates.")
        ph, pw = patches.shape[1:3]
        # Coordinates must refer to the same pixel scale as the patch dimensions.
        span_x = int(coords[:,0].max()) + pw
        span_y = int(coords[:,1].max()) + ph
        scale = min(display_size / span_x, display_size / span_y)
        width = max(1, int(np.ceil(span_x * scale)))
        height = max(1, int(np.ceil(span_y * scale)))
        canvas = Image.new("RGB", (width, height), "white")
        sums = np.zeros((height, width), np.float32)
        counts = np.zeros_like(sums)
        boxes = []
        for i, (x, y) in enumerate(coords):
            x0, y0 = int(x*scale), int(y*scale)
            x1, y1 = min(width, max(x0+1, int(np.ceil((x+pw)*scale)))), min(height, max(y0+1, int(np.ceil((y+ph)*scale))))
            patch = Image.fromarray(patches[i].astype(np.uint8)).resize((x1-x0, y1-y0))
            canvas.paste(patch, (x0,y0))
            sums[y0:y1,x0:x1] += weights[i]
            counts[y0:y1,x0:x1] += 1
            if i in selected:
                boxes.append((x0,y0,x1-1,y1-1))
        present = counts > 0
        attention = np.divide(sums, counts, out=np.zeros_like(sums), where=present)
        low, high = np.percentile(attention[present], [5, 99])
        scaled = np.clip((attention-low)/max(float(high-low), 1e-12), 0, 1)
        marked = canvas.copy()
        draw = ImageDraw.Draw(marked)
        for box in boxes:
            draw.rectangle(box, outline=(220, 20, 20), width=2)
        fig, ax = plt.subplots(1,3,figsize=(15,5))
        ax[0].imshow(canvas)
        ax[0].set_title("Reconstructed patch view")
        ax[1].imshow(canvas)
        ax[1].imshow(np.ma.masked_where(~present, scaled), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax[1].set_title("Relative attention")
        ax[2].imshow(marked)
        ax[2].set_title("Top 5% attention patches")
        for a in ax:
            a.axis("off")
        fig.suptitle(f"Model prediction: {CLASS_NAMES[pred]} ({probs[pred]:.2%})")
        fig.tight_layout()
        fig.savefig(out / "attention_heatmap.png", dpi=200)
        plt.close(fig)

        rows = min(top_k, len(weights))
        fig, axes = plt.subplots((rows+1)//2, 2, figsize=(6, 3*((rows+1)//2)), squeeze=False)
        for i, ax in enumerate(axes.flat):
            ax.axis("off")
            if i < rows:
                ix = int(order[i])
                ax.imshow(patches[ix])
                ax.set_title(f"Rank {i+1} | Att: {weights[ix]:.6f}")
        fig.tight_layout()
        fig.savefig(out / "top_k_patches.png", dpi=200)
        plt.close(fig)
    print("Predicted:", CLASS_NAMES[pred], "probabilities:", probs)
    print("Saved private visualization outputs:", out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--h5", required=True)
    p.add_argument("--npy", required=True)
    p.add_argument("--model-dir", default="checkpoints")
    p.add_argument("--output", default="results/generated/attention")
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--fold", type=int, choices=range(5), help="Optional single checkpoint, otherwise ensemble")
    a = p.parse_args()
    visualize(a.h5, a.npy, a.model_dir, a.output, a.top_k, range(5) if a.fold is None else [a.fold])


if __name__ == "__main__":
    main()
