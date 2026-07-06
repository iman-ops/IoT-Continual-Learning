import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        # Residual + LayerNorm for stability across experiences
        return self.norm(x + self.net(x))


class DNNNet(nn.Module):
    """
    EWC-friendly DNN for IoT-23 tabular data.
    - No BatchNorm (avoids BN drift in class-incremental learning)
    - Residual blocks to reduce forgetting
    - LayerNorm for stable normalization
    """
    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.2):
        super().__init__()

        self.input = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(512),
        )

        self.block1 = ResidualBlock(dim=512, hidden=256, dropout=dropout)
        self.block2 = ResidualBlock(dim=512, hidden=256, dropout=dropout)

        self.head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(256),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        x = x.float()
        x = self.input(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.head(x)
