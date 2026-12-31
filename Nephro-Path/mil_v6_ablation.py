"""Run controlled V6 ablations with the same training settings and folds."""
import argparse
from functools import partial
import torch
import torch.nn as nn
from mil_train_5fold_v6 import add_training_args, run_cv

class KidneyMILModelAblation(nn.Module):
    def __init__(self,
                 use_entropy=True,
                 use_instance_dropout=True,
                 use_fusion=True,
                 use_temperature=True):

        super().__init__()

        self.use_entropy = use_entropy
        self.use_instance_dropout = use_instance_dropout
        self.use_fusion = use_fusion
        self.use_temperature = use_temperature

        self.feature_proj = nn.Sequential(
            nn.Linear(2048, 256),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.attention = nn.Sequential(
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.layer_norm = nn.LayerNorm(256)
        self.classifier = nn.Linear(256, 3)

        if self.use_temperature:
            self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):

        H = self.feature_proj(x)

        # Instance Dropout
        if self.training and self.use_instance_dropout:
            mask = torch.rand(H.size(0), device=H.device) > 0.3
            if mask.sum() > 0:
                H = H[mask]

        A = self.attention(H)

        if self.use_temperature:
            A = A / torch.clamp(self.temperature, min=0.7)

        A = torch.softmax(A, dim=0)

        att_rep = torch.sum(A * H, dim=0)

        if self.use_fusion:
            mean_rep = torch.mean(H, dim=0)
            bag_rep = 0.7 * att_rep + 0.3 * mean_rep
        else:
            bag_rep = att_rep

        bag_rep = self.layer_norm(bag_rep)
        output = self.classifier(bag_rep.unsqueeze(0))

        return output, A



VARIANTS = {
    "full": {},
    "no-instance-dropout": {"use_instance_dropout": False},
    "no-temperature": {"use_temperature": False},
    "no-entropy": {"use_entropy": False},
    "no-fusion": {"use_fusion": False},
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_training_args(p)
    p.add_argument("--variant", choices=["all", *VARIANTS], default="all")
    args = p.parse_args()
    selected = VARIANTS if args.variant == "all" else {args.variant: VARIANTS[args.variant]}
    for name, flags in selected.items():
        print(f"\n===== {name} =====")
        run_cv(args, factory=partial(KidneyMILModelAblation, **flags),
               use_entropy=flags.get("use_entropy", True))


if __name__ == "__main__":
    main()
