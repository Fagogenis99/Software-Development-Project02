"""
Utility module to load datasets from common libraries (MNIST, etc.)
without manual parsing.

Currently implemented:
- load_mnist: returns (60000, 784) float32 array.
"""

import numpy as np
from pathlib import Path


def load_mnist(root: str, normalize: bool = False) -> np.ndarray:
    """
    Load the MNIST training set using torchvision and return an array
    of shape (60000, 784).

    Parameters
    ----------
    root : str
        Directory where the MNIST data will be stored.
    normalize : bool
        If True, keep pixel values in [0, 1].
        If False, scale them to [0, 255].

    Returns
    -------
    x : np.ndarray
        Array of shape (n_samples, 784), dtype float32.
    """
    import torchvision
    from torchvision import transforms

    root_path = Path(root)
    root_path.mkdir(exist_ok=True, parents=True)

    dataset = torchvision.datasets.MNIST(
        root=str(root_path),
        train=True,
        download=True,
        transform=transforms.ToTensor(),  # tensor in [0,1]
    )

    x_list = []
    for idx in range(len(dataset)):
        image, _ = dataset[idx]          # image: (1, 28, 28)
        x_list.append(image.view(-1).numpy())  # flatten to (784,)

    x = np.array(x_list, dtype=np.float32)     # (60000, 784)

    if not normalize:
        x = x * 255.0  # [0,1] -> [0,255]

    return x


# SIFT DATASET loading #todo