from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


def generate_distributed_datasets(k: int, alpha: float, save_dir: str) -> None:
    """
    Load FashionMNIST, partition into k client subsets using Dirichlet(alpha),
    and save one file per client into save_dir.
    Suggested output:
    save_dir/client_0.pt, save_dir/client_1.pt, ..., save_dir/client_{k-1}.pt
    Each file should contain the samples of that client (e.g., tensors ’x’ and ’y’,
    or indices pointing to the original dataset).
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    dataset = FashionMNIST(
        root=save_path / ".raw_data",
        train=True,
        download=True,
        transform=ToTensor(),
    )

    labels = dataset.targets.numpy()
    rng = np.random.default_rng(seed=42)
    client_indices = [[] for _ in range(k)]

    for class_id in range(10):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)

        # Split each class across clients using Dirichlet proportions.
        proportions = rng.dirichlet(np.full(k, alpha))
        split_points = (np.cumsum(proportions)[:-1] * len(class_indices)).astype(int)
        class_splits = np.split(class_indices, split_points)

        for cid, indices in enumerate(class_splits):
            client_indices[cid].extend(indices.tolist())

    # Make sure every client can have both train and validation samples.
    for cid, indices in enumerate(client_indices):
        while len(indices) < 2:
            largest_client = max(range(k), key=lambda i: len(client_indices[i]))
            indices.append(client_indices[largest_client].pop())

    for cid, indices in enumerate(client_indices):
        x = torch.stack([dataset[i][0] for i in indices])
        y = torch.tensor([dataset[i][1] for i in indices], dtype=torch.long)
        torch.save({"x": x, "y": y}, save_path / f"client_{cid}.pt")
        print(f"Client {cid}: {len(y)} samples")


def load_client_data(cid: int, data_dir: str, batch_size: int) -> tuple[DataLoader, DataLoader]:
    """
    Load the dataset of client ’cid’ from save_dir and return:
    - train_dataloader
    - val_dataloader
    The function should read the file produced by generate_distributed_datasets,
    then split the client’s samples into train/validation sets.
    """
    client_file = Path(data_dir) / f"client_{cid}.pt"
    data = torch.load(client_file)
    dataset = TensorDataset(data["x"], data["y"])

    # Each client keeps part of its local data for validation.
    val_size = max(1, int(0.2 * len(dataset)))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size)
    return train_dataloader, val_dataloader


if __name__ == "__main__":
    data_dir = "./smoke_data"

    generate_distributed_datasets(k=5, alpha=0.5, save_dir=data_dir)

    files = sorted(Path(data_dir).glob("client_*.pt"))
    print(f"Created {len(files)} client files")

    train_loader, val_loader = load_client_data(cid=0, data_dir=data_dir, batch_size=32)

    x_batch, y_batch = next(iter(train_loader))

    print(f"Client 0 train batches: {len(train_loader)}")
    print(f"Client 0 val batches: {len(val_loader)}")
    print(f"One train batch x shape: {x_batch.shape}")
    print(f"One train batch y shape: {y_batch.shape}")
