import numpy as np
import torch
from typing import Dict, Any, Tuple, List
from time import perf_counter
import argparse

from src.nlsh_build import load_nlsh_index


def brute_force_knn_with_range(
    X: np.ndarray,
    q: np.ndarray,
    k: int = 10,
    R: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    
    # Brute-force L2 k-NN search + R-near neighbors.
    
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
    # Neural LSH k-NN search using the learned MLP and inverted lists.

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
        # Degenerate case, fallback to full brute force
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
    Write to file f the results for ONE query
    in the format required by the PDF / assignment.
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


def parse_args_search():
    parser = argparse.ArgumentParser(
        description="Neural LSH search (demo: use saved MNIST index)."
    )

    parser.add_argument(
        "-i",
        "--index-dir",
        type=str,
        default="indices/mnist_nlsh",
        help="Directory of the Neural LSH index (default: indices/mnist_nlsh)",
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default="output_demo.txt",
        help="Output file path (default: output_demo.txt)",
    )

    parser.add_argument(
        "-type",
        "--data-type",
        type=str,
        default="mnist",
        help="Data type (currently only 'mnist' demo is implemented).",
    )

    parser.add_argument(
        "-N",
        "--num-neighbors",
        type=int,
        default=10,
        help="Number of nearest neighbors N (default: 10).",
    )

    parser.add_argument(
        "-R",
        "--radius",
        type=float,
        default=2.0,
        help="Radius R for R-near neighbors (default: 2.0 for demo).",
    )

    parser.add_argument(
        "-T",
        "--top-blocks",
        type=int,
        default=2,
        help="How many top blocks T to probe (multi-probe) (default: 2).",
    )

    parser.add_argument(
        "--queries",
        type=int,
        default=5,
        help="How many queries to test (randomly chosen from dataset) (default: 5).",
    )

    return parser.parse_args()


def main():
    # Demo version with CLI:
    #   - Loads Neural LSH index from disk.
    #   - Selects a few random queries from the dataset.
    #   - For each query:
    #       * Neural LSH approximate search
    #       * Brute-force true search
    #   - Computes AF, Recall@N, QPS, tApproximateAverage, tTrueAverage
    #   - Writes results to the output file (same style as the 1st assignment).
    args = parse_args_search()

    if args.data_type != "mnist":
        raise NotImplementedError(
            f"Currently only 'mnist' demo is implemented, got type={args.data_type}"
        )

    index = load_nlsh_index(args.index_dir, device="cpu")
    X = index["X"]
    n, d = X.shape

    METHOD_NAME = "NeuralLSH"
    N = args.num_neighbors
    R = args.radius
    T = args.top_blocks
    n_queries = min(args.queries, n)

    # Random queries from the dataset
    np.random.seed(0)
    query_indices = np.random.choice(n, size=n_queries, replace=False)

    af_values: List[float] = []
    recall_values: List[float] = []
    approx_times: List[float] = []
    true_times: List[float] = []

    with open(args.output, "w") as f:
        for idx in query_indices:
            q = X[idx]
            query_id = int(idx)

            # Approximate search (Neural LSH)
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

            # True search (brute force)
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

            # AF
            if len(nn_dist_true) > 0 and len(nn_dist_approx) > 0:
                true_best = float(nn_dist_true[0])
                approx_best = float(nn_dist_approx[0])
                if true_best > 1e-12:
                    af = approx_best / true_best
                else:
                    af = 1.0
                af_values.append(af)

            # Recall@N
            true_set = set(nn_idx_true.tolist())
            approx_set = set(nn_idx_approx.tolist())
            overlap = len(true_set & approx_set)
            denom = min(N, len(true_set)) if len(true_set) > 0 else 1
            recall_q = overlap / denom
            recall_values.append(recall_q)

            # Write per-query results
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
            print("", file=f)

        # Summaries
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

    print(f"Demo search finished. Results written to: {args.output}")


if __name__ == "__main__":
    main()
