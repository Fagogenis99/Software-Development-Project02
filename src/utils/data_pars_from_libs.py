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


def load_sift_fvecs(filename, c_cont=True):
    fv = np.fromfile(filename, dtype=np.float32)
    if fv.size == 0:
        return np.zeros((0, 0))
    dim = fv.view(np.int32)[0]
    assert dim > 0
    fv = fv.reshape(-1, 1 + dim)
    if not all(fv.view(np.int32)[:, 0] ==dim):
        raise IOError("Non uniform vector sizes in " + filename)
    fv = fv[:, 1:]
    if c_cont:
        fv = fv.copy()
    
    return fv
    

def load_dataset(data_root: str, data_type: str, normalize: bool = False):
    """
    Ενιαίο entrypoint για να φορτώνουμε datasets ανά τύπο.

    Υποστηρίζονται:
      - "mnist": μέσω torchvision, επιστρέφει (60000, 784)
      - "sift" : φορτώνει sift_base.fvecs από το data_root
    """
    data_type = data_type.lower()
    root = Path(data_root)

    if data_type == "mnist":
        return load_mnist(data_root, normalize=normalize)

    elif data_type == "sift":
        # Περιμένουμε να υπάρχει: <data_root>/sift_base.fvecs
        base_file = root / "sift_base.fvecs"
        if not base_file.is_file():
            raise FileNotFoundError(
                f"expected sift_base.fvecs under {root}, but not found"
            )

        x = load_sift_fvecs(str(base_file))  # shape (n, 128), float32

        if normalize:
            norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
            x = x / norms

        return x

    else:
        raise ValueError(
            f"Unknown data_type={data_type}. Supported: 'mnist', 'sift'"
        )
