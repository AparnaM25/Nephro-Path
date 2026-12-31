import tempfile
from pathlib import Path
import unittest
import pandas as pd
from manifest import read_manifest, check_separation, feature_key
from split_dataset import split


class ManifestTests(unittest.TestCase):
    def test_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            df = pd.DataFrame([
                {"slide_id": f"group{c}/fictional_{i}.npy", "label": c}
                for c in range(3) for i in range(15)
            ])
            df.to_csv(root / "full.csv", index=False)
            split(root / "full.csv", root)
            dev, test = read_manifest(root/"development.csv"), read_manifest(root/"test.csv")
            check_separation(dev, test)
            self.assertEqual(len(dev) + len(test), 45)
            self.assertEqual(set(test.label), {0,1,2})

    def test_overlap(self):
        first = pd.DataFrame({"slide_id": ["a.npy"], "label": [0]})
        with self.assertRaises(ValueError):
            check_separation(first, first)

    def test_shared_patient(self):
        first = pd.DataFrame({"slide_id": ["a.npy"], "label": [0], "patient_id": ["dummy"]})
        second = first.assign(slide_id="b.npy")
        with self.assertRaises(ValueError):
            check_separation(first, second)

    def test_relative_path(self):
        self.assertEqual(feature_key("HKD/fictional"), "HKD/fictional.npy")
        with self.assertRaises(ValueError):
            feature_key("../private.npy")

    def test_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"bad.csv"
            pd.DataFrame({"slide_id": ["a", "a.npy"], "label": [0,0]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                read_manifest(path)


if __name__ == "__main__":
    unittest.main()
