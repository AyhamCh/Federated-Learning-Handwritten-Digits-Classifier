import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNMnist(nn.Module):
    """
    Improved CNN for MNIST (Federated Learning friendly)
    """

    def __init__(self):
        super(CNNMnist, self).__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)      # 28x28 → 14x14
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)      # 14x14 → 7x7
        )

        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)

        x = torch.flatten(x, 1)

        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        return x


if __name__ == "__main__":
    model = CNNMnist()
    x = torch.randn(1, 1, 28, 28)
    y = model(x)
    print("Output shape:", y.shape)
