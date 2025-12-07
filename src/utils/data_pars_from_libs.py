from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional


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


def load_sift_fvecs(
    filename: str | Path,
    max_n: Optional[int] = None,
    normalize: bool = False,
) -> np.ndarray:
    """
    Load SIFT1M base vectors from an .fvecs file in TexMex format.

    Format per vector (little-endian):
      int32 dim
      float32[dim] coordinates

    We use np.memmap so δεν φορτώνουμε *όλο* το αρχείο στη RAM.
    """
    filename = Path(filename)
    if not filename.is_file():
        raise FileNotFoundError(f"SIFT file not found: {filename}")

    # Διαβάζουμε τη διάσταση από τα πρώτα 4 bytes
    with filename.open("rb") as f:
        dim_arr = np.fromfile(f, dtype=np.int32, count=1)
        if dim_arr.size == 0:
            return np.zeros((0, 0), dtype=np.float32)
        d = int(dim_arr[0])
        if d <= 0:
            raise IOError(f"Invalid dimension {d} in {filename}")

    # Υπολογίζουμε πόσα vectors έχει συνολικά το αρχείο
    file_size = filename.stat().st_size
    bytes_per_vec = 4 * (1 + d)  # int32 dim + d * float32
    n_total = file_size // bytes_per_vec

    # Χρησιμοποιούμε memmap: mapping ολόκληρο το αρχείο, αλλά πραγματικά στη RAM
    # θα υλοποιηθούν μόνο οι σελίδες που διαβάζουμε.
    mm = np.memmap(filename, dtype=np.float32, mode="r")
    mm = mm.reshape(n_total, 1 + d)  # κάθε γραμμή: [dim, x1, ..., xd]

    # Κρατάμε μέχρι max_n αν ζητήθηκε
    if max_n is not None and max_n < n_total:
        mm = mm[:max_n, :]
        n_total = max_n

    # Πετάμε την πρώτη στήλη (το dim) και κρατάμε μόνο τα features
    X = np.array(mm[:, 1:], dtype=np.float32)  # πραγματικό ndarray (max_n x d)

    if normalize:
        # π.χ. L2-normalization (optional, αν το θες)
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        X = X / norms

    return X


def load_dataset(
    data_root: str,
    data_type: str,
    normalize: bool = False,
    max_n: Optional[int] = None,
) -> np.ndarray:
    """
    Ενιαίο entrypoint για να φορτώνουμε datasets ανά τύπο.

    Parameters
    ----------
    data_root : str
        Root directory for datasets. For SIFT, expect data_root/sift/sift_base.fvecs
    data_type : str
        "mnist" or "sift"
    normalize : bool
        For mnist: [0,1] if True, [0,255] if False.
        For sift : optional L2-normalization if True (προαιρετικό).
    max_n : int or None
        If given, load at most max_n vectors (ειδικά χρήσιμο για SIFT1M).
    """
    data_type = data_type.lower()

    if data_type == "mnist":
        # εδώ max_n το αγνοούμε για απλότητα· θα φιλτράρεις μετά στην build_nlsh_index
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
