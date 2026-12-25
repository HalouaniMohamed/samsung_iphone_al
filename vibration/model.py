"""The classifier: a small network with two hidden layers."""

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class Classifier:
    def __init__(self, x: np.ndarray, y: np.ndarray, epochs: int = 30):
        # The scale comes from the first training data only. If it also used the
        # test data, the model would know something about the test.
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 1e-8
        self.network = nn.Sequential(
            nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 2)
        )
        self._train(x, y, epochs)

    def _train(self, x, y, epochs):
        data = TensorDataset(self._tensor(x), torch.from_numpy(y).long())
        loader = DataLoader(data, batch_size=64, shuffle=True)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=1e-3)
        loss_function = nn.CrossEntropyLoss()
        for _ in range(epochs):
            for x_batch, y_batch in loader:
                optimizer.zero_grad()
                loss_function(self.network(x_batch), y_batch).backward()
                optimizer.step()

    def continue_training(self, x, y, epochs: int = 15) -> "Classifier":
        """Return a trained copy. This model does not change."""
        model = copy.deepcopy(self)
        model._train(x, y, epochs)
        return model

    def _tensor(self, x) -> torch.Tensor:
        return torch.from_numpy((x - self.mean) / self.std).float()

    @torch.no_grad()
    def probabilities(self, x) -> np.ndarray:
        return torch.softmax(self.network(self._tensor(x)), dim=1).numpy()

    def accuracy(self, x, y) -> float:
        return float((self.probabilities(x).argmax(axis=1) == y).mean())
