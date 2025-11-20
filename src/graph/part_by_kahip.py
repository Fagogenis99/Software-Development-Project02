import numpy as np
from typing import Tuple, List
import kahip 

from .build_knn import build_knn_graph

def convert_to_weighted_undirected(
    knn_indices: np.ndarray,
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    Converts the directed k-NN graph (knn_indices)  
    to an undirected weighted graph as per the neural lsh theory 
    Entry:
    knn_indices : np.ndarray, shape (n, k)
        knn_indices[i, :] = indices of k nearest neighbors of i

    neural lsh theory:
    - we initally have directed edges i -> j if j ∈ NN_k(i).
    - Symmetrization: {i,j} ∈ E if j ∈ NN_k(i) or i ∈ NN_k(j).
    - Edge weights:
        * 2 if i ↔ j (mutual neighbors)
        * 1 if it is one-sided (only from i -> j or from j -> i)

    Exit:
    adj_lists : List[List[int]]
        adj_lists[i] = list of j neighbors of the i node (undirected)
    weight_lists : List[List[int]]
        weight_lists[i][t] = wigth for the edge (i, adj_lists[i][t]) ∈ {1, 2}
    """
    if knn_indices.ndim != 2:
        raise ValueError("knn_indices must be 2d array of shape (n, k), we got shape {knn_indices.shape}")
    
    n, k = knn_indices.shape

    #key: (u, v) edge with u < v, value = 1 or 2
    edge_w = {} #empty dict for wights of edges

    for i in range(n):
        for j in knn_indices[i]:
            j = int(j)  #ensure it is int
            if j < 0 or j >= n:
                raise ValueError(f"Invalid neighbor index {j} for node {i} with n={n}") #bounds check
            
            if i == j: #skip self loops
                continue

            u, v = (i, j) if i < j else (j, i) #giving an order to the edge

            prev_w = edge_w.get((u, v), 0) #get previous weight or 0 if not present
            if prev_w == 0:
                edge_w[(u, v)] = 1 #one sided edge
            elif prev_w == 1:
                edge_w[(u, v)] = 2 #mutual edge
            #if prev_w == 2, do nothing, already mutual

    #now that  we have all edges and their weights in edge_w stored
    #we will convert them to adjacency lists for later conversion to csr matrix

    adjacency_lists: List[List[int]] = [[] for _ in range(n)]
    weight_lists: List[List[int]] = [[] for _ in range(n)]

    for (u, v), w in edge_w.items():
        adjacency_lists[u].append(v)
        weight_lists[u].append(w)

        adjacency_lists[v].append(u)
        weight_lists[v].append(w)
    
    return adjacency_lists, weight_lists

""" comment for readme use:Παίρνω τις k-NN λίστες (directed: i → j).
Φτιάχνω ένα dictionary από μη κατευθυνόμενες ακμές (u,v) με u < v.
Αν μια ακμή τη δω μόνο από τη μία μεριά, παίρνει βάρος 1.
Αν τη δω και από τις δύο (i→j και j→i), τότε είναι mutual neighbor και βάζω βάρος 2.
Τελικά, φτιάχνω adjacency lists για κάθε κόμβο με τα αντίστοιχα βάρη. """

def convert_adjacency_to_csr(
    adjacency_lists: List[List[int]],
    weight_lists: List[List[int]],
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """
    Converting adjacency list to given CSR format (xadj, adjncy, adjcwgt, vwgt) as required by kahip partitioning functions
    Entry:
         adjacency_lists[i]: List of neighbors of node i
         weight_lists[i]: List of weights for edges from node i to its neighbors
    Exit:
        xadj: Aggregate #neighbors 
        adjncy:  Flattened neighbor indices (0-based).
        adjcwgt: Edge weights (importance / penalty to cut).
        vwgt: Node weights (here all 1)
    """

    n = len(adjacency_lists)
    if n != len(weight_lists):
        raise ValueError("adjacency lists and list of weights must have the same length\n")
    
    xadj: List[int] = [0]  #starting with 0
    adjncy: List[int] = []
    adjcwgt: List[int] = []

    for i in range(n):
        neighbors = adjacency_lists[i]
        weights = weight_lists[i]
        if len(neighbors) != len(weights):
            raise ValueError(f"Node {i} has different number of neighbors and weights\n")
    
        adjncy.extend(neighbors) #exteding neighbors elements individually onto adjncy
        adjcwgt.extend(weights) #exteding weights elements individually onto adjcwgt
        xadj.append(len(adjncy))  #aggregate count until now

    vwgt = [1] * n  

    return xadj, adjncy, adjcwgt, vwgt

"""comment for LATER README USE: Παίρνω τις adjacency lists, και τις "στρώνω" σε ένα μεγάλο μονοδιάστατο vector adjncy.
Το xadj[i] μου λέει από ποιο index του adjncy ξεκινάνε οι γείτονες του i,
και xadj[i+1] πού τελειώνουν.
Δηλαδή γείτονες του i = adjncy[xadj[i]:xadj].
Το adjcwgt έχει τα αντίστοιχα weights, και vwgt είναι 1 για κάθε node."""

def build_weighted_knn_csr(
    X: np.ndarray,
    k: int,
    L2: str = "euclidean",
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """X -> k_nn- > directed knn graph ->
       undirected weighted grapgh ->
       csr -> xadj, adjncy, adjcwgt, vwgt
    Entry:
        X: np.ndarray, shape (n, d)
            Input dataset
        k: int
            Number of nearest neighbors for the initial k-NN graph
        metric: str
            Distance metric for k-NN(L2)
    Exit(kahip input):
        xadj: List[int]
            CSR xadj array
        adjncy: List[int]
            CSR adjncy array
        adjcwgt: List[int]
            CSR adjcwgt array
        vwgt: List[int]
            CSR vwgt array
    """

    knn_indices = build_knn_graph(X, k=k, metric=L2, return_distances=False)  #(n, k)

    adj_lists, w_lists = convert_to_weighted_undirected(knn_indices)

    xadj, adjncy, adjcwgt, vwgt = convert_adjacency_to_csr(adj_lists, w_lists)

    return xadj, adjncy, adjcwgt, vwgt #returning csr format for kahip

def kahip_partition(
    X: np.ndarray,
    k: int,
    nblocks: int,
    imbalance: float = 0.03,
    seed: int = 1,
    metric: str = "euclidean",
    mode: int = 2, #strong
    suppress_output: bool = True, 
):
    """Entry: 
        as explained in slides
        Exit:
        edgecut: int
            Total weight of cut edges
        blocks: List[int]
            blocks[i] = block assignment of node i(0 to nblocks-1)        
    """

    