import torch
import torch.nn as nn


class KidneyMILModelV6(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=256, num_classes=3, dropout=0.5):
        super().__init__()

        self.feature_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):

        H = self.feature_proj(x)

        # Instance dropout
        if self.training:
            mask = torch.rand(H.size(0), device=H.device) > 0.3
            if mask.sum() > 0:
                H = H[mask]

        A = self.attention(H)
        A = A / self.temperature.clamp(min=0.7)
        A = torch.softmax(A, dim=0)

        att_rep = torch.sum(A * H, dim=0)
        mean_rep = torch.mean(H, dim=0)

        # Fusion (important!)
        bag_rep = 0.7 * att_rep + 0.3 * mean_rep

        bag_rep = self.layer_norm(bag_rep)

        output = self.classifier(bag_rep.unsqueeze(0))

        return output, A