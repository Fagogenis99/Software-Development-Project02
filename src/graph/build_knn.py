import numpy as np
from sklearn.neighbors import NearestNeighbors

def build_knn_graph(X: np.ndarray, k: int = 10, metric: str = "euclidean", return_distances: bool = False):
    """
    Build a k-nearest neighbors graph from the given data.

    Parameters:
    - X: np.ndarray
        The input data of shape (n_samples, n_features).
    - k: int
        The number of nearest neighbors to consider.
    - metric: str
        The distance metric to use(L2).
    - return_distances: bool
        Whether to return distances along with indices.

    Returns:
    - indices: np.ndarray
        Indices of the k-nearest neighbors for each sample.
    - distances: np.ndarray (optional)
        Distances to the k-nearest neighbors for each sample.
    """

    if X.ndim != 2:
        raise ValueError("Input data X must be 2d (n_samples, n_features)")

    n_samples = X.shape[0]
    if k >= n_samples:
        raise ValueError(f"Number of neighbors k={k} must be less than number of samples {n_samples}")
    
    #making sure that we have float32  which is good and effiscient here
    X = X.astype(np.float32)

    #making a nn model
    neighbors = NearestNeighbors(n_neighbors=k+1, algorithm='auto', metric=metric, n_jobs=-1)

    #fitting the model
    neighbors.fit(X)

    #we request k+1 neighbors for every point of the dataset
    distances, indices = neighbors.kneighbors(X, return_distance=True)

    #the first neighbor is the point itself, so we exclude it by removing the first column
    knn_indices = indices[:, 1:] #(n_samples, k)
    knn_distances = distances[:, 1:] #(n_samples, k)

    if return_distances:
        return knn_indices, knn_distances
    else:
        return knn_indices
    