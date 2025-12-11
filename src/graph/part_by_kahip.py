import numpy as np
from typing import Tuple, List
import kahip

from .build_knn import (
    build_knn_graph_sklearn,
    build_knn_graph_cpp,
)



def convert_to_weighted_undirected(
    knn_indices: np.ndarray,
) -> Tuple[List[List[int]], List[List[int]]]:
    
    # Convert a directed k-NN graph (knn_indices) to an undirected weighted graph
    # as in the Neural LSH description.

    # Entry
    # -----
    # knn_indices : np.ndarray, shape (n, k)
    #     knn_indices[i, :] = indices of k nearest neighbors of i (directed).

    # Neural LSH theory
    # -----------------
    # - Initially we have directed edges i -> j if j ∈ NN_k(i).
    # - Symmetrization: {i,j} ∈ E if j ∈ NN_k(i) OR i ∈ NN_k(j).
    # - Edge weights:
    #     * 2 if i ↔ j (mutual neighbors),
    #     * 1 if it is one-sided (only i -> j or only j -> i).

    # Exit
    # ----
    # adjacency_lists : List[List[int]]
    #     adjacency_lists[i] = list of j neighbors of node i (undirected).
    # weight_lists : List[List[int]]
    #     weight_lists[i][t] = weight for edge (i, adjacency_lists[i][t]) ∈ {1, 2}.
    
    if knn_indices.ndim != 2:
        raise ValueError(
            f"knn_indices must be 2D array of shape (n, k), got shape {knn_indices.shape}"
        )

    n, k = knn_indices.shape

    # key: (u, v) with u < v
    # value: 1 or 2 (edge weight)
    edge_w = {}

    for i in range(n):
        for j in knn_indices[i]:
            j = int(j)  # ensure Python int
            if j < 0 or j >= n:
                raise ValueError(
                    f"Invalid neighbor index {j} for node {i} with n={n}"
                )
            if i == j:
                # skip self-loops
                continue

            # normalize order so (u,v) has u < v
            u, v = (i, j) if i < j else (j, i)

            prev_w = edge_w.get((u, v), 0)
            if prev_w == 0:
                # first time we see this undirected edge → one-sided so far
                edge_w[(u, v)] = 1
            elif prev_w == 1:
                # second time (from the other direction) → mutual
                edge_w[(u, v)] = 2
            # if prev_w == 2 → already mutual, nothing to change

    # Convert to adjacency lists with weights (symmetric)
    adjacency_lists: List[List[int]] = [[] for _ in range(n)]
    weight_lists: List[List[int]] = [[] for _ in range(n)]

    for (u, v), w in edge_w.items():
        adjacency_lists[u].append(v)
        weight_lists[u].append(w)

        adjacency_lists[v].append(u)
        weight_lists[v].append(w)

    # Optional: sort neighbors for deterministic ordering (useful for debugging)
    for i in range(n):
        zipped = sorted(
            zip(adjacency_lists[i], weight_lists[i]),
            key=lambda x: x[0],
        )
        adjacency_lists[i] = [j for j, _ in zipped]
        weight_lists[i] = [w for _, w in zipped]

    return adjacency_lists, weight_lists


def convert_adjacency_to_csr(
    adjacency_lists: List[List[int]],
    weight_lists: List[List[int]],
) -> Tuple[List[int], List[int], List[int], List[int]]:

    # Convert adjacency lists to CSR format (vwgt, xadj, adjcwgt, adjncy)
    # as required by KaHIP.

    # Entry
    # -----
    # adjacency_lists[i] : List[int]
    #     Neighbors of node i.
    # weight_lists[i] : List[int]
    #     Weights for edges from node i to its neighbors.

    # Exit
    # ----
    # vwgt : List[int]
    #     Node weights (here all 1).
    # xadj : List[int]
    #     CSR row pointer. Neighbors of i are in adjncy[xadj[i] : xadj[i+1]].
    # adjcwgt : List[int]
    #     Edge weights corresponding to adjncy.
    # adjncy : List[int]
    #     Neighbor indices (0-based).

    n = len(adjacency_lists)
    if n != len(weight_lists):
        raise ValueError(
            "adjacency_lists and weight_lists must have the same length"
        )

    xadj: List[int] = [0]
    adjncy: List[int] = []
    adjcwgt: List[int] = []

    for i in range(n):
        neighbors = adjacency_lists[i]
        weights = weight_lists[i]
        if len(neighbors) != len(weights):
            raise ValueError(
                f"Node {i} has different number of neighbors and weights "
                f"({len(neighbors)} vs {len(weights)})"
            )

        adjncy.extend(neighbors)
        adjcwgt.extend(weights)
        xadj.append(len(adjncy))

    vwgt = [1] * n
    return vwgt, xadj, adjcwgt, adjncy


def build_weighted_knn_csr(
    X: np.ndarray,
    k: int,
    metric: str = "euclidean",
    use_cpp: bool = False,
    cpp_params: dict = None,
):

    # Build weighted k-NN graph → convert to CSR.
    # Can use sklearn (exact) or C++ (approximate).

    # Parameters
    # ----------
    # use_cpp : bool
    #     If True → run the C++ executable to build KNN graph.
    #     If False → use sklearn brute force.

    # cpp_params : dict
    #     {
    #         "exe_path": ".../search",
    #         "data_path": "...",
    #         "data_type": "mnist" | "sift",
    #         "index_path": "knn.bin",
    #         "method": "ivf" | "cube" | "lsh" | "pq",
    #         "extra_args": [...]
    #     }

    # -------------------------------------
    #  Choose Python sklearn or C++ ANN
    # -------------------------------------
    if use_cpp:
        if cpp_params is None:
            raise ValueError("cpp_params must be provided if use_cpp=True")

        knn_indices = build_knn_graph_cpp(
            exe_path=cpp_params["exe_path"],
            data_path=cpp_params["data_path"],
            data_type=cpp_params["data_type"],
            K=k,
            index_path=cpp_params["index_path"],
            method=cpp_params.get("method", "ivf"),
            extra_args=cpp_params.get("extra_args", None),
        )
    else:
        knn_indices, _ = build_knn_graph_sklearn(
            X,
            k=k,
            metric=metric,
            return_distances=False,
        )

    #Build weighted + symmetric graph
    adj_lists, w_lists = convert_to_weighted_undirected(knn_indices)

    #Convert to CSR
    return convert_adjacency_to_csr(adj_lists, w_lists)


def kahip_partition(
    X: np.ndarray,
    k: int,
    nblocks: int,
    imbalance: float = 0.03,
    seed: int = 1,
    metric: str = "euclidean",
    mode: int = 2,  # STRONG
    suppress_output: bool = True,
    use_cpp: bool = False,
    cpp_params: dict = None,
):
    # Build a weighted k-NN graph from X, convert it to CSR, and run KaHIP.

    # Entry
    # -----
    # X : np.ndarray, shape (n, d)
    #     Input dataset.
    # k : int
    #     Number of neighbors for the k-NN graph.
    # nblocks : int
    #     Number of partitions (blocks) to create.
    # imbalance : float
    #     Allowed imbalance between block weights (e.g., 0.03 for 3%).
    # seed : int
    #     Random seed for KaHIP.
    # metric : str
    #     Distance metric for k-NN (e.g. "euclidean").
    # mode : int
    #     KaHIP mode, e.g. 0=FAST, 1=ECO, 2=STRONG.
    # suppress_output : bool
    #     If True, KaHIP will not print to stdout.

    # Exit
    # ----
    # edgecut : int
    #     Total weight of cut edges.
    # blocks : List[int]
    #     blocks[i] ∈ {0, ..., nblocks-1} is the part assignment of node i.
    vwgt, xadj, adjcwgt, adjncy = build_weighted_knn_csr (
        X,
        k=k,
        metric=metric,
        use_cpp=use_cpp
        , cpp_params=cpp_params
    )

    supress_output = 1 if suppress_output else 0  # note spelling in kahip

    edgecut, blocks = kahip.kaffpa(
        vwgt,       # vertex weights
        xadj,       # CSR row pointer
        adjcwgt,    # edge weights
        adjncy,     # adjacency
        nblocks,    # number of blocks
        imbalance,  # imbalance
        supress_output,
        seed,
        mode,
    )

    return edgecut, blocks


if __name__ == "__main__":
    # Tiny self-test: 5 points on a line
    points = np.array(
        [
            [0.0],
            [1.0],
            [2.0],
            [3.0],
            [4.0],
        ],
        dtype=np.float32,
    )
    k = 2
    nblocks = 2

    print("Testing build_weighted_knn_csr on 5 points...")
    vwgt, xadj, adjcwgt, adjncy = build_weighted_knn_csr(points, k=k)

    print("vwgt   :", vwgt)
    print("xadj   :", xadj)
    print("adjcwgt:", adjcwgt)
    print("adjncy :", adjncy)

    for i in range(len(points)):
        start = xadj[i]
        end = xadj[i + 1]
        neigh = adjncy[start:end]
        w = adjcwgt[start:end]
        print(f"Node {i} neighbors:", list(zip(neigh, w)))

    print("\nTesting kahip_partition on 5 points...")
    edgecut, blocks = kahip_partition(
        X=points,
        k=k,
        nblocks=nblocks,
        imbalance=0.03,
        seed=1,
        metric="euclidean",
        mode=2,
        suppress_output=True,
    )
    print("edgecut:", edgecut)
    print("blocks :", blocks)
