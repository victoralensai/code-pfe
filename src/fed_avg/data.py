"""Loading PathMNIST et splitting images between hospitals."""
from pathlib import Path

import numpy as np
from torch.utils.data import Subset


def load_pathmnist(root: Path, max_train: int | None, subset_seed: int = 12345):
    """Load PathMNIST in memory

    Raises:
        ValueError: max_train must be between 1 and the length of train

    Returns:
        Subset: the subset of train
        test: the test set
        labels: the labels of the test set
        indices: the indices of the test set
    """
    from medmnist import PathMNIST
    from torchvision import transforms

    root.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    )
    train = PathMNIST(root=str(root), split="train", download=True, transform=transform)
    test = PathMNIST(root=str(root), split="test", download=True, transform=transform)
    indices = np.arange(len(train))
    if max_train is not None:
        if not 1 <= max_train <= len(train):
            raise ValueError(f"max_train must be between 1 and {len(train)}.")
        indices = np.sort(
            np.random.default_rng(subset_seed).choice(indices, max_train, replace=False)
        )
    labels = train.labels.reshape(-1)[indices]
    return Subset(train, indices.tolist()), test, labels, indices


def make_partitions(
    labels: np.ndarray,
    num_clients: int,
    split: str,
    seed: int,
    alpha: float = 0.5,
) -> list[np.ndarray]:
    """Return hospital indices (a partition)

    Raises:
        ValueError: at least one images per hospital
        ValueError: split must be == 'iid' or == 'dirichlet'
        ValueError: 0 < alpha < oo
        RuntimeError: if hospital are empty after the loop

    Returns:
        List: list of clients permutation
    """
    labels = np.asarray(labels).reshape(-1)
    if not 1 <= num_clients <= len(labels):
        raise ValueError("At least one image per hospital.")
    if split not in {"iid", "dirichlet"}:
        raise ValueError("split must be 'iid' or 'dirichlet'.")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be strictly positive and finite.")
    rng = np.random.default_rng(seed)
    if split == "iid":
        return list(np.array_split(rng.permutation(len(labels)), num_clients))

    for _ in range(1000):
        clients: list[list[int]] = [[] for _ in range(num_clients)]
        for label in np.unique(labels):
            indices = rng.permutation(np.flatnonzero(labels == label))
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            sizes = rng.multinomial(len(indices), proportions)
            chunks = np.split(indices, np.cumsum(sizes)[:-1])
            for client, chunk in zip(clients, chunks, strict=True):
                client.extend(chunk.tolist())
        if all(clients):
            return [rng.permutation(client) for client in clients]
    raise RuntimeError("Empty hospital after 1000 runs : try increasing train or alpha.")


def class_counts(labels: np.ndarray, partitions: list[np.ndarray]) -> np.ndarray:
    """Returns a line per hospital, a column per PathMNIST class (0 to 8)

    Returns:
        matrix: lines are hostpitals, columns are PathMNIST classes
    """
    return np.stack(
        [np.bincount(labels[indices], minlength=9) for indices in partitions]
    )
