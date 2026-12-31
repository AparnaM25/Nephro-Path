"""Create development and held-out test manifests from a private full manifest."""
import argparse
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedGroupKFold
from manifest import read_manifest, check_separation, require_classes


def split(path, output, seed=42):
    df = read_manifest(path)
    require_classes(df, 5)
    if "patient_id" in df:
        # First group-stratified fold is held out, roughly 20%.
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        dev_i, test_i = next(splitter.split(df, df.label, df.patient_id))
        dev, test = df.iloc[dev_i], df.iloc[test_i]
    else:
        dev, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=seed)
    check_separation(dev, test)
    require_classes(dev, 5)
    require_classes(test)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    dev.to_csv(output / "development.csv", index=False)
    test.to_csv(output / "test.csv", index=False)
    print(f"Development: {len(dev)} slides; held-out test: {len(test)} slides")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", default="data/full_slide_labels.csv")
    p.add_argument("--output", default="data/manifests")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    split(a.csv, a.output, a.seed)


if __name__ == "__main__":
    main()
