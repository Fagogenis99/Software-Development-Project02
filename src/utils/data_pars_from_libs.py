from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional


def load_mnist(root: str, normalize: bool = False) -> np.ndarray:
    # Load the MNIST training set using torchvision and return an array
    # of shape (60000, 784).

    # Parameters
    # ----------
    # root : str
    #     Directory where the MNIST data will be stored.
    # normalize : bool
    #     If True, keep pixel values in [0, 1].
    #     If False, scale them to [0, 255].

    # Returns
    # -------
    # x : np.ndarray
    #     Array of shape (n_samples, 784), dtype float32.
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
        image, _ = dataset[idx]                  # image: (1, 28, 28)
        x_list.append(image.view(-1).numpy())    # flatten to (784,)

    x = np.array(x_list, dtype=np.float32)       # (60000, 784)

    if not normalize:
        x = x * 255.0  # [0,1] -> [0,255]

    return x


def load_sift_fvecs(
    filename: str | Path,
    max_n: Optional[int] = None,
    normalize: bool = False,
) -> np.ndarray:
    # Load SIFT1M base vectors from an .fvecs file in TexMex format.

    # Format per vector (little-endian):
    #   int32 dim
    #   float32[dim] coordinates

    # We use np.memmap so we don't load the entire file into RAM.
    filename = Path(filename)
    if not filename.is_file():
        raise FileNotFoundError(f"SIFT file not found: {filename}")

    # Read the dimension from the first 4 bytes
    with filename.open("rb") as f:
        dim_arr = np.fromfile(f, dtype=np.int32, count=1)
        if dim_arr.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        d = int(dim_arr[0])
        if d <= 0:
            raise IOError(f"Invalid dimension {d} in {filename}")

    # Compute how many vectors the file contains in total
    file_size = filename.stat().st_size
    bytes_per_vec = 4 * (1 + d)  # int32 dim + d * float32
    n_total = file_size // bytes_per_vec

    # Use memmap: we map the whole file, but only the pages we access
    # are actually loaded into RAM.
    mm = np.memmap(filename, dtype=np.float32, mode="r")
    mm = mm.reshape(n_total, 1 + d)  # each row: [dim, x1, ..., xd]

    # Keep at most max_n vectors if requested
    if max_n is not None and max_n < n_total:
        mm = mm[:max_n, :]
        n_total = max_n

    # Drop the first column (the dim) and keep only the features
    X = np.array(mm[:, 1:], dtype=np.float32)  # real ndarray (max_n x d)

    if normalize:
        # e.g. L2-normalization (optional, if desired)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        X = X / norms

    return X


def load_dataset(
    data_root: str,
    data_type: str,
    normalize: bool = False,
    max_n: Optional[int] = None,
) -> np.ndarray:
    # Parameters
    # ----------
    # data_root : str
    #     Root directory for datasets. For SIFT, expect data_root/sift/sift_base.fvecs
    # data_type : str
    #     "mnist" or "sift"
    # normalize : bool
    #     For mnist: [0,1] if True, [0,255] if False.
    #     For sift : optional L2-normalization if True (optional).
    # max_n : int or None
    #     If given, load at most max_n vectors (especially useful for SIFT1M).

    data_type = data_type.lower()

    if data_type == "mnist":
        # Here we ignore max_n for simplicity; you can subsample later in build_nlsh_index
        return load_mnist(data_root, normalize=normalize)

    elif data_type == "sift":
        root_path = Path(data_root)
        sift_path = root_path / "sift" / "sift_base.fvecs"
        if not sift_path.is_file():
            raise FileNotFoundError(
                f"expected sift_base.fvecs under {root_path / 'sift'}, but not found"
            )
        return load_sift_fvecs(sift_path, max_n=max_n, normalize=normalize)

    else:
        raise ValueError(f"Unknown data_type={data_type}. Supported: 'mnist' and 'sift'.")
