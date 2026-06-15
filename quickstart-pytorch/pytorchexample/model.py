from __future__ import annotations

from collections import OrderedDict
from typing import List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class CustomFashionModel(nn.Module):
    """
    FashionMNIST classifier + local utilities for federated learning:
    - forward(): inference
    - train_epoch(): one local training epoch
    - test_epoch(): one local evaluation epoch
    - get_model_parameters(): export parameters as list[np.ndarray]
    - set_model_parameters(): load parameters from list[np.ndarray]
    """

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        global_params: dict[str, torch.Tensor] | None = None,
        fedprox_mu: float = 0.0,
        scaffold_local_control_variate: dict[str, torch.Tensor] | None = None,
        scaffold_global_control_variate: dict[str, torch.Tensor] | None = None,
    ) -> Tuple[float, float]:
        self.train()
        self.to(device)

        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            outputs = self(x)
            loss = criterion(outputs, y)

            if global_params is not None and fedprox_mu > 0.0:
                proximal_term = torch.tensor(0.0, device=device)
                for name, param in self.named_parameters():
                    proximal_term += torch.sum((param - global_params[name]) ** 2)
                loss = loss + (fedprox_mu / 2.0) * proximal_term

            loss.backward()
            if (
                scaffold_local_control_variate is not None
                and scaffold_global_control_variate is not None
            ):
                for name, param in self.named_parameters():
                    if param.grad is not None:
                        param.grad += (
                            scaffold_global_control_variate[name]
                            - scaffold_local_control_variate[name]
                        )
            optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def train_one_step(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
    ) -> Tuple[float, float]:
        """Train on one mini-batch only, used for FedSGD."""
        self.train()
        self.to(device)

        x, y = next(iter(train_loader))
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        outputs = self(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        accuracy = (outputs.argmax(dim=1) == y).sum().item() / y.size(0)
        return loss.item(), accuracy

    @torch.no_grad()
    def test_epoch(
        self,
        test_loader: DataLoader,
        criterion: nn.Module,
        device: torch.device,
    ) -> Tuple[float, float]:
        self.eval()
        self.to(device)

        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            outputs = self(x)
            loss = criterion(outputs, y)

            total_loss += loss.item() * y.size(0)
            correct += (outputs.argmax(dim=1) == y).sum().item()
            total += y.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total
        return avg_loss, accuracy

    def get_model_parameters(self) -> List[np.ndarray]:
        return [value.cpu().numpy() for _, value in self.state_dict().items()]

    def set_model_parameters(self, params: List[np.ndarray]) -> None:
        state_dict = OrderedDict(
            (key, torch.tensor(value))
            for (key, _), value in zip(self.state_dict().items(), params)
        )
        self.load_state_dict(state_dict, strict=True)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torch.randn(64, 1, 28, 28)
    y = torch.randint(0, 10, (64,))

    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)

    model = CustomFashionModel()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    train_loss, train_acc = model.train_epoch(loader, criterion, optimizer, device)
    step_loss, step_acc = model.train_one_step(loader, criterion, optimizer, device)
    eval_loss, eval_acc = model.test_epoch(loader, criterion, device)

    params = model.get_model_parameters()
    new_model = CustomFashionModel()
    new_model.set_model_parameters(params)

    print(f"Train loss: {train_loss:.4f}, train acc: {train_acc:.4f}")
    print(f"Step loss: {step_loss:.4f}, step acc: {step_acc:.4f}")
    print(f"Eval loss: {eval_loss:.4f}, eval acc: {eval_acc:.4f}")
    print(f"Number of parameter tensors: {len(params)}")
