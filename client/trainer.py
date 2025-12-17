import torch
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F
import copy


class LocalTrainer:
    """
    Local training logic for one federated client
    """

    def __init__(
        self,
        model,
        trainset,
        idxs,
        device="cpu",
        lr=0.001,
        batch_size=32,
        local_epochs=5
    ):
        self.device = device
        self.model = copy.deepcopy(model).to(self.device)
        self.trainset = trainset
        self.idxs = list(idxs)

        self.batch_size = batch_size
        self.local_epochs = local_epochs

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-4
        )

    def train(self):
        self.model.train()

        if len(self.idxs) == 0:
            return None, None

        train_loader = DataLoader(
            Subset(self.trainset, self.idxs),
            batch_size=self.batch_size,
            shuffle=True
        )

        epoch_losses = []

        for _ in range(self.local_epochs):
            batch_losses = []

            for data, target in train_loader:
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = F.cross_entropy(output, target)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=5.0
                )

                self.optimizer.step()
                batch_losses.append(loss.item())

            epoch_losses.append(sum(batch_losses) / len(batch_losses))

        return self.model.state_dict(), sum(epoch_losses) / len(epoch_losses)
