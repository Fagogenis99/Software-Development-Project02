import numpy as np
import torch
from typing import Dict, Any, Tuple, List
from time import perf_counter

from src.nlsh_build import build_nlsh_index_mnist


def brute_force_knn_with_range(
    X: np.ndarray,
    q: np.ndarray,
    k: int = 10,
    R: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Brute-force L2 k-NN search + R-near neighbors.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Dataset.
    q : np.ndarray, shape (d,)
        Query vector.
    k : int
        Number of nearest neighbors.
    R : float
        Range radius for R-near neighbors (in L2).

    Returns
    -------
    nn_idx : np.ndarray, shape (k_eff,)
        Indices of the k nearest neighbors (global indices in X).
    nn_dist : np.ndarray, shape (k_eff,)
        True L2 distances to the k nearest neighbors.
    r_neighbors : List[int]
        Global indices i such that ||X[i] - q||_2 <= R.
    """
    q = q.astype(np.float32)
    diff = X - q[None, :]           # (n, d)
    d2 = np.sum(diff * diff, axis=1)
    d = np.sqrt(d2)                 # (n,)

    n = X.shape[0]
    k_eff = min(k, n)

    # top-k by true distance
    nn_idx = np.argpartition(d, k_eff - 1)[:k_eff]
    nn_idx = nn_idx[np.argsort(d[nn_idx])]
    nn_dist = d[nn_idx]

    # R-near neighbors (by true distance)
    r_neighbors = np.where(d <= R)[0].tolist()

    return nn_idx, nn_dist, r_neighbors


def nlsh_knn_query(
    index: Dict[str, Any],
    q: np.ndarray,
    top_blocks: int = 1,
    k: int = 10,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Neural LSH k-NN search using the learned MLP and inverted lists.

    Parameters
    ----------
    index : Dict[str, Any]
        As returned by build_nlsh_index_mnist:
          - "X": np.ndarray, (n, d)
          - "blocks": np.ndarray, (n,)
          - "inv_lists": List[List[int]]
          - "model": trained BlockMLP
    q : np.ndarray, shape (d,)
        Query vector.
    top_blocks : int
        How many most likely blocks to use (multi-probe T).
    k : int
        Number of neighbors to return.

    Returns
    -------
    nn_idx_global : np.ndarray, shape (k_eff,)
        Indices in the original X array (approximate neighbors).
    nn_dist : np.ndarray, shape (k_eff,)
        L2 distances (computed only on candidate set).
    chosen_blocks : List[int]
        The blocks that were selected by the MLP for this query.
    """
    X = index["X"]
    inv_lists: List[List[int]] = index["inv_lists"]
    model = index["model"]

    n, d = X.shape
    q = q.astype(np.float32)

    # 1) Run MLP to get block probabilities
    model.eval()
    device = next(model.parameters()).device

    with torch.no_grad():
        q_t = torch.from_numpy(q[None, :]).to(device)  # (1, d)
        logits = model(q_t)                            # (1, nblocks)
        probs = torch.softmax(logits, dim=1)           # (1, nblocks)
        top_vals, top_idx = torch.topk(probs, k=top_blocks, dim=1)
        chosen_blocks = top_idx[0].cpu().tolist()

    # 2) Collect candidates from chosen blocks
    candidate_indices: List[int] = []
    for b in chosen_blocks:
        candidate_indices.extend(inv_lists[b])

    if len(candidate_indices) == 0:
        # degenerate case, fallback to full brute force
        print("Warning: no candidates in selected blocks, falling back to full search.")
        diff = X - q[None, :]
        d2 = np.sum(diff * diff, axis=1)
        d = np.sqrt(d2)
        k_eff = min(k, n)
        nn_idx = np.argpartition(d, k_eff - 1)[:k_eff]
        nn_idx = nn_idx[np.argsort(d[nn_idx])]
        return nn_idx, d[nn_idx], []

    # Unique + sorted candidate indices
    candidate_indices = sorted(set(candidate_indices))
    cand_X = X[candidate_indices]   # (Nc, d)

    # 3) Compute distances only on candidates
    diff = cand_X - q[None, :]
    d2 = np.sum(diff * diff, axis=1)
    d = np.sqrt(d2)

    k_eff = min(k, len(candidate_indices))
    nn_local = np.argpartition(d, k_eff - 1)[:k_eff]
    nn_local = nn_local[np.argsort(d[nn_local])]
    nn_dist = d[nn_local]

    nn_idx_global = np.array([candidate_indices[i] for i in nn_local], dtype=np.int64)
    return nn_idx_global, nn_dist, chosen_blocks


def write_query_result(
    f,
    method_name: str,
    query_id: int,
    nn_ids_approx: np.ndarray,
    nn_dists_approx: np.ndarray,
    nn_ids_true: np.ndarray,
    nn_dists_true: np.ndarray,
    r_neighbors_ids: List[int],
):
    """
    Γράφει στο αρχείο f τα αποτελέσματα για ΕΝΑ query
    στη μορφή:
    <METHOD NAME> [Neural LSH]
    Query: ...
    Nearest neighbor-1: ...
    distanceApproximate: ...
    distanceTrue: ...
    ...
    R-near neighbors:
    ...
    """
    print(f"{method_name} [Neural LSH]", file=f)
    print(f"Query: {query_id}", file=f)

    k_eff = min(len(nn_ids_approx), len(nn_ids_true))
    for j in range(k_eff):
        print(f"Nearest neighbor-{j+1}: {int(nn_ids_approx[j])}", file=f)
        print(f"distanceApproximate: {float(nn_dists_approx[j])}", file=f)
        print(f"distanceTrue: {float(nn_dists_true[j])}", file=f)

    print("R-near neighbors:", file=f)
    for rid in r_neighbors_ids:
        print(int(rid), file=f)


def main():
    """
    Demo version:
      - Χτίζει Neural LSH index σε subset MNIST (2000 points).
      - Διαλέγει μερικά τυχαία queries από το dataset.
      - Για κάθε query τρέχει:
          * Neural LSH approximate search
          * Brute-force true search
      - Υπολογίζει:
          * AF (μόνο για τον 1ο neighbor)
          * Recall@N
          * QPS, tApproximateAverage, tTrueAverage
      - Γράφει τα αποτελέσματα στο αρχείο output_demo.txt
        στη μορφή του PDF.

    Αργότερα, αυτό το main() θα αντικατασταθεί από version
    με parsing από -d, -q, -i, -o.
    """
    # 1) Build demo index (MNIST subset)
    index = build_nlsh_index_mnist(
        n=2000,
        k=10,
        nblocks=16,
        hidden_dims=(512, 256),
        num_epochs=10,
        batch_size=256,
        lr=1e-3,
    )

    X = index["X"]
    n, d = X.shape

    # Παράμετροι "αλγορίθμου" (σε πλήρη version θα έρχονται από CLI)
    METHOD_NAME = "NeuralLSH"
    N = 10          # N nearest neighbors
    R = 2.0         # range radius για το demo (στην εργασία θα έρχεται από -R)
    T = 2           # top_blocks (multi-probe T)

    # Queries: εδώ διαλέγουμε λίγα σημεία από το ίδιο dataset
    np.random.seed(0)
    n_queries = 5
    query_indices = np.random.choice(n, size=n_queries, replace=False)

    # Για global metrics
    af_values: List[float] = []       # approximation factors (1 per query)
    recall_values: List[float] = []   # recall@N (1 per query)
    approx_times: List[float] = []    # χρόνοι approximate search
    true_times: List[float] = []      # χρόνοι true search

    output_path = "output_demo.txt"
    with open(output_path, "w") as f:
        for q_i, idx in enumerate(query_indices):
            q = X[idx]
            query_id = int(idx)

            # --- Approximate search (Neural LSH) ---
            t0 = perf_counter()
            nn_idx_approx, nn_dist_approx, chosen_blocks = nlsh_knn_query(
                index,
                q,
                top_blocks=T,
                k=N,
            )
            t1 = perf_counter()
            t_approx = t1 - t0
            approx_times.append(t_approx)

            # --- True search (brute-force) ---
            t0 = perf_counter()
            nn_idx_true, nn_dist_true, r_neighbors = brute_force_knn_with_range(
                X,
                q,
                k=N,
                R=R,
            )
            t1 = perf_counter()
            t_true = t1 - t0
            true_times.append(t_true)

            # --- AF για τον 1ο neighbor ---
            if len(nn_dist_true) > 0:
                true_best = float(nn_dist_true[0])
                approx_best = float(nn_dist_approx[0])
                if true_best > 1e-12:
                    af = approx_best / true_best
                else:
                    af = 1.0  # αν true_best ~ 0, ορίζουμε AF=1 για να αποφύγουμε division by zero
                af_values.append(af)

            # --- Recall@N για αυτό το query ---
            true_set = set(nn_idx_true.tolist())
            approx_set = set(nn_idx_approx.tolist())
            overlap = len(true_set & approx_set)
            recall_q = overlap / min(N, len(true_set)) if len(true_set) > 0 else 0.0
            recall_values.append(recall_q)

            # --- Γράψιμο αποτελεσμάτων αυτού του query στο αρχείο ---
            write_query_result(
                f,
                METHOD_NAME,
                query_id,
                nn_idx_approx,
                nn_dist_approx,
                nn_idx_true,
                nn_dist_true,
                r_neighbors,
            )

            # Προαιρετικά, κενή γραμμή ανάμεσα στα queries
            print("", file=f)

        # --- Συγκεντρωτικά metrics στο τέλος του αρχείου ---
        avg_af = sum(af_values) / len(af_values) if af_values else 0.0
        avg_recall = sum(recall_values) / len(recall_values) if recall_values else 0.0
        avg_t_approx = sum(approx_times) / len(approx_times) if approx_times else 0.0
        avg_t_true = sum(true_times) / len(true_times) if true_times else 0.0

        total_approx_time = sum(approx_times)
        qps = n_queries / total_approx_time if total_approx_time > 0 else 0.0

        print(f"Average AF: {avg_af}", file=f)
        print(f"Recall@N: {avg_recall}", file=f)
        print(f"QPS: {qps}", file=f)
        print(f"tApproximateAverage: {avg_t_approx}", file=f)
        print(f"tTrueAverage: {avg_t_true}", file=f)

    print(f"Demo search finished. Results written to: {output_path}")


if __name__ == "__main__":
    main()
