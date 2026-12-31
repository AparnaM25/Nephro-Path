import importlib.util
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class ModelTests(unittest.TestCase):
    def test_forward(self):
        import torch
        from mil_model_v6 import KidneyMILModelV6
        model = KidneyMILModelV6().eval()
        x = torch.randn(10, 2048)
        logits, attention = model(x)
        self.assertEqual(tuple(logits.shape), (1,3))
        self.assertEqual(tuple(attention.shape), (10,1))
        self.assertAlmostEqual(attention.sum().item(), 1.0, places=5)
        self.assertTrue(torch.isfinite(logits).all().item())

    def test_sampling(self):
        from mil_dataset_v6 import KidneyFeatureBagsV6
        import torch
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            np.save(path/"dummy.npy", np.random.default_rng(0).normal(size=(400,2048)).astype(np.float32))
            ds = KidneyFeatureBagsV6(pd.DataFrame({"slide_id":["dummy.npy"],"label":[1]}),path)
            a, label = ds[0]
            b, _ = ds[0]
            self.assertEqual(tuple(a.shape), (384,2048))
            self.assertEqual(label.item(), 1)
            self.assertTrue(torch.equal(a,b))


if __name__ == "__main__":
    unittest.main()
