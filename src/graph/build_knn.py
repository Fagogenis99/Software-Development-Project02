import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import Tuple


def build_knn_graph(
    X: np.ndarray,
    k: int = 10,
    metric: str = "euclidean",
    return_distances: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a k-nearest neighbors graph from the given data.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
        Input data.
    k : int
        Number of nearest neighbors (excluding the point itself).
    metric : str
        Distance metric to use (e.g. "euclidean").
    return_distances : bool
        If True, also return distances to neighbors.

    Returns
    -------
    knn_indices : np.ndarray, shape (n_samples, k)
        knn_indices[i, :] are the indices of the k nearest neighbors of point i.
    knn_distances : np.ndarray, shape (n_samples, k), optional
        Distances to the k nearest neighbors (only if return_distances=True).
    """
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


if __name__ == "__main__":
    # tiny self-test
    X = np.array([[0.0],
                  [1.0],
                  [2.0],
                  [3.0],
                  [4.0]], dtype=np.float32)
    k = 2
    idx, dist = build_knn_graph(X, k=k, metric="euclidean", return_distances=True)
    print("k-NN indices:\n", idx)
    print("k-NN distances:\n", dist)
