"""Train the V6 model on five development folds, never on the held-out test set."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from manifest import read_manifest, check_separation, require_classes
from mil_model_v6 import KidneyMILModelV6
from mil_dataset_v6 import KidneyFeatureBagsV6


def add_training_args(p):
    p.add_argument("--csv", default="data/manifests/development.csv")
    p.add_argument("--test-csv", default="data/manifests/test.csv")
    p.add_argument("--features", default="data/features")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-patches", type=int, default=384)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=7)


def run_cv(args, factory=KidneyMILModelV6, use_entropy=True, checkpoint_dir=None):
    if args.epochs < 1 or args.patience < 1:
        raise ValueError("epochs and patience must be positive.")
    df, test = read_manifest(args.csv), read_manifest(args.test_csv)
    check_separation(df, test)
    require_classes(df, 5)
    require_classes(test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "patient_id" in df:
        skf = StratifiedGroupKFold(5, shuffle=True, random_state=args.seed)
        splits = skf.split(df, df.label, df.patient_id)
    else:
        skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
        splits = skf.split(df, df.label)
    scores = []
    for fold, (train_idx, val_idx) in enumerate(splits):
        seed = args.seed + fold
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]
        require_classes(train_df)
        require_classes(val_df)
        train_ds = KidneyFeatureBagsV6(train_df, args.features, args.max_patches, training=True, seed=seed)
        val_ds = KidneyFeatureBagsV6(val_df, args.features, args.max_patches, seed=seed)
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        model = factory().to(device)
        counts = train_df.label.value_counts().reindex(range(3)).to_numpy()
        weights = len(train_df) / (3 * counts)
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        best, wait = -1.0, 0
        print(f"\n===== FOLD {fold + 1} =====")
        for epoch in range(args.epochs):
            model.train()
            for features, label in train_loader:
                features, label = features.squeeze(0).to(device), label.view(-1).to(device)
                optimizer.zero_grad()
                output, attention = model(features)
                loss = criterion(output, label)
                if use_entropy:
                    entropy = -torch.sum(attention * torch.log(attention + 1e-8)) / attention.size(0)
                    loss = loss - 0.01 * entropy
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.eval()
            predictions, labels = [], []
            with torch.inference_mode():
                for features, label in val_loader:
                    logits, _ = model(features.squeeze(0).to(device))
                    predictions.append(logits.argmax(dim=1).item())
                    labels.append(label.item())
            score = balanced_accuracy_score(labels, predictions)
            print(f"Epoch {epoch + 1} | Balanced accuracy: {score:.4f}")
            if score > best:
                best, wait = score, 0
                if checkpoint_dir is not None:
                    directory = Path(checkpoint_dir)
                    directory.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), directory / f"mil_v6_fold{fold}.pth")
            else:
                wait += 1
                if wait >= args.patience:
                    break
        scores.append(best)
        print(f"Best fold balanced accuracy: {best:.4f}")
    print("Fold scores:", [round(s, 4) for s in scores])
    print(f"Mean CV balanced accuracy: {np.mean(scores):.4f}")
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_args(p)
    p.add_argument("--model-dir", default="checkpoints")
    args = p.parse_args()
    run_cv(args, checkpoint_dir=args.model_dir)


if __name__ == "__main__":
    main()
