from __future__ import annotations
import subprocess
from pathlib import Path


import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Tuple, Optional, List


def build_knn_graph_sklearn(
    X: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
    return_distances: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:

    # Build a k-nearest neighbors graph from the given data.

    # Parameters
    # ----------
    # X : np.ndarray, shape (n_samples, n_features)
    #     Input data.
    # k : int
    #     Number of nearest neighbors (excluding the point itself).
    # metric : str
    #     Distance metric to use (e.g. "euclidean").
    # return_distances : bool
    #     If True, also return distances to neighbors.

    # Returns
    # -------
    # knn_indices : np.ndarray, shape (n_samples, k)
    #     knn_indices[i, :] are the indices of the k nearest neighbors of point i.
    # knn_distances : np.ndarray, shape (n_samples, k), optional
    #     Distances to the k nearest neighbors (only if return_distances=True).
    
    if X.ndim != 2:
        raise ValueError("Input data X must be 2D (n_samples, n_features)")

    n_samples = X.shape[0]
    if k >= n_samples:
        raise ValueError(
            f"Number of neighbors k={k} must be less than number of samples {n_samples}"
        )

    # ensure float32 for efficiency
    X = X.astype(np.float32)

    # scikit-learn k-NN model
    nn_model = NearestNeighbors(
        n_neighbors=k + 1,   # we will drop self
        algorithm="auto",
        metric=metric,
        n_jobs=-1,
    )
    nn_model.fit(X)

    # query k+1 neighbors (including self)
    distances, indices = nn_model.kneighbors(X, return_distance=True)

    # first neighbor is always the point itself → drop first column
    knn_indices = indices[:, 1:]    # (n_samples, k)
    knn_distances = distances[:, 1:]  # (n_samples, k)

    if return_distances:
        return knn_indices, knn_distances
    else:
        return knn_indices, None

#Read Binary from c++(Porject 1)
def load_knn_binary(path: str | Path) -> np.ndarray:

    # Load a k-NN graph from the binary format written by brute::save_knn_binary in C++ (Project 1)

    # Format:
    #     int32 n
    #     int32 K
    #     int32[n*K] neighbor indices (row-major: for each i, K neighbors)

    # Returns
    # -------
    # knn_indices : np.ndarray, shape (n, K), dtype=int32

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"k-NN binary file not found: {path}")

    with path.open("rb") as f:
        header = np.fromfile(f, dtype=np.int32, count=2)
        if header.size < 2:
            raise IOError(f"File too short: {path}")
        n, K = int(header[0]), int(header[1])

        data = np.fromfile(f, dtype=np.int32)
        if data.size != n * K:
            raise IOError(
                f"Unexpected data size in {path}: got {data.size}, expected {n*K}"
            )

    knn_idx = data.reshape(n, K)
    return knn_idx


#Calling C++ executable in "-build_knn" mode and loading the result
def build_knn_graph_cpp(
    exe_path: str | Path,
    data_path: str | Path,
    data_type: str,
    K: int,
    index_path: str | Path,
    method: str = "ivf",
    extra_args: Optional[List[str]] = None,
    check: bool = True,
) -> np.ndarray:
    
    # Build a k-NN graph by calling the C++ 'search' executable (Project 1)
    # in -build_knn mode, then load the resulting binary file.

    # Parameters
    # ----------
    # exe_path : str or Path
    #     Path to the C++ executable, "../Software-Development-Project1/search".
    # data_path : str or Path
    #     Path to the base dataset file (MNIST idx3-ubyte or SIFT .fvecs).
    # data_type : str
    #     "mnist" or "sift" (passed to -type).
    # K : int
    #     Number of neighbors for the k-NN graph.
    # index_path : str or Path
    #     Where to save/read the binary k-NN graph file (argument to -i).
    # method : str
    #     Which ANN method to use from Project 1 to build the graph:
    #     "lsh", "cube", "ivf", or "pq".
    #     (Corresponds to cfg.knn_method in C++.)
    # extra_args : list[str], optional
    #     Extra flags to pass to the executable, e.g. ["-kclusters", "50", "-nprobe", "5"].
    # check : bool
    #     If True, raises CalledProcessError on non-zero return code.

    # Returns
    # -------
    # knn_indices : np.ndarray, shape (n, K), dtype=int32
    #     Neighbor indices produced by the chosen C++ method.
    
    exe_path = Path(exe_path)
    data_path = Path(data_path)
    index_path = Path(index_path)

    if not exe_path.is_file():
        raise FileNotFoundError(f"C++ executable not found: {exe_path}")
    if not data_path.is_file():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    data_type = data_type.lower()
    if data_type not in ("mnist", "sift"):
        raise ValueError(f"data_type must be 'mnist' or 'sift', got {data_type}")

    method = method.lower()
    if method not in ("lsh", "cube", "ivf", "pq"):
        raise ValueError(f"method must be one of 'lsh','cube','ivf','pq', got {method}")

    # Construct the command for `search`
    cmd = [
        str(exe_path),
        "-d", str(data_path),
        "-type", data_type,
        "-build_knn",
        "-K", str(K),
        "-i", str(index_path),
        "-build_knn_method", method,
    ]

    if extra_args:
        cmd.extend(extra_args)

    print("[build_knn_graph_cpp] Running command:")
    print("  ", " ".join(cmd))

    # Call C++ executable
    subprocess.run(cmd, check=check)

    # Load the resulting binary k-NN graph
    knn_idx = load_knn_binary(index_path)
    print(
        f"[build_knn_graph_cpp] Loaded k-NN graph from {index_path} "
        f"with shape {knn_idx.shape}"
    )
    return knn_idx


if __name__ == "__main__":
    # tiny self-test
    X = np.array([[0.0],
                  [1.0],
                  [2.0],
                  [3.0],
                  [4.0]], dtype=np.float32)
    k = 2
    idx, dist = build_knn_graph_sklearn(X, k=k, metric="euclidean", return_distances=True)
    print("k-NN indices:\n", idx)
    print("k-NN distances:\n", dist)
