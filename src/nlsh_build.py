import numpy as np
import torch
from pathlib import Path
import pickle
import argparse

from collections import Counter
from typing import List, Dict, Any, Sequence, Optional

from src.utils.data_pars_from_libs import load_dataset
from src.graph.part_by_kahip import kahip_partition


from src.models.mlp import BlockMLP, train_block_mlp


def save_nlsh_index(index, out_dir: str):
    """
    Αποθηκεύει το Neural LSH index σε έναν φάκελο out_dir.

    Αποθηκεύουμε:
      - X.npy        : το dataset (n, d)
      - blocks.npy   : τα block assignments (n,)
      - inv_lists.pkl: οι inverted lists (λίστα από λίστες indices)
      - model.pt     : το PyTorch MLP μοντέλο (ολόκληρο object)
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    X = index["X"]
    blocks = index["blocks"]
    inv_lists = index["inv_lists"]
    model = index["model"]

    # 1) Dataset & blocks
    np.save(out_path / "X.npy", X)
    np.save(out_path / "blocks.npy", blocks)

    # 2) Inverted lists (λίστα από λίστες int)
    with open(out_path / "inv_lists.pkl", "wb") as f:
        pickle.dump(inv_lists, f)

    # 3) MLP model (ολόκληρο object – PyTorch pickling)
    torch.save(model, out_path / "model.pt")

    print(f"[save_nlsh_index] Saved X, blocks, inv_lists, model to {out_path}")


def load_nlsh_index(out_dir: str, device: str = "cpu"):
    """
    Φορτώνει ένα Neural LSH index από φάκελο out_dir.

    Επιστρέφει dict:
      - "X": np.ndarray (n, d)
      - "blocks": np.ndarray (n,)
      - "inv_lists": List[List[int]]
      - "model": PyTorch MLP (στο σωστό device)
    """
    out_path = Path(out_dir)

    X = np.load(out_path / "X.npy")
    blocks = np.load(out_path / "blocks.npy")

    with open(out_path / "inv_lists.pkl", "rb") as f:
        inv_lists = pickle.load(f)

    model = torch.load(out_path / "model.pt", map_location=device)
    model.to(device)
    model.eval()

    print(f"[load_nlsh_index] Loaded index from {out_path}")
    print(f"  X shape      : {X.shape}")
    print(f"  blocks shape : {blocks.shape}")
    print(f"  #blocks      : {blocks.max() + 1}")
    print(f"  #inv_lists   : {len(inv_lists)}")

    return {
        "X": X,
        "blocks": blocks,
        "inv_lists": inv_lists,
        "model": model,
    }


def build_inverted_lists(blocks: np.ndarray, nblocks: int) -> List[List[int]]:
    """
    Build inverted lists from block assignments.

    blocks[i] = block id of point i.
    """
    inv_lists: List[List[int]] = [[] for _ in range(nblocks)]
    n = blocks.shape[0]

    for i in range(n):
        b = int(blocks[i])
        inv_lists[b].append(i)

    return inv_lists


def build_nlsh_index(
    data_root: str,
    data_type: str,
    n: int = 2000,
    k: int = 10,
    nblocks: int = 16,
    hidden_dims: Sequence[int] = (512, 256),
    num_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
    knn_backend: str = "sklearn",
    cpp_exe: Optional[str] = None,
    cpp_data_file: Optional[str] = None,
    cpp_data_type: Optional[str] = None,
    cpp_index_file: str = "indices/knn_graph.bin",
    cpp_knn_method: str = "ivf",
    cpp_extra_args: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Build a Neural LSH index on a subset of a dataset (MNIST or SIFT).

    Steps:
      1) Load dataset (MNIST / SIFT) and keep first n points.
      2) Build k-NN graph (either via sklearn brute-force or C++ Project1 ANN),
         symmetrize + weights + CSR.
      3) Run KaHIP partition → block labels.
      4) Train BlockMLP to predict blocks from x.
      5) Build inverted lists (block -> list of indices).

    Returns
    -------
    index : Dict[str, Any]
        "X", "blocks", "inv_lists", "model"
    """
    data_type = data_type.lower()

    # 1) Load dataset
    print(f"Loading {data_type.upper()} from {data_root}...")
    # Για MNIST τυπικά normalize=True (pixels in [0,1]),
    # για SIFT μπορούμε να αφήσουμε normalize=False εκτός αν θέλουμε ρητά L2-normalization.
    normalize = (data_type == "mnist")

    X_all = load_dataset(data_root, data_type, normalize=normalize)
    n_total, dim = X_all.shape

    if n > n_total:
        print(f"Requested n={n} but dataset has only {n_total} points. Using n={n_total}.")
        n = n_total

    X = X_all[:n]
    n_samples = n
    print(f"Using subset: n={n_samples}, dim={dim}")

    # 2) KaHIP partition (k-NN graph + CSR done inside kahip_partition)
    print(f"\nRunning KaHIP partition with k={k}, nblocks={nblocks}...")
    knn_backend = knn_backend.lower()
    if knn_backend not in ("sklearn", "cpp"):
        raise ValueError(f"knn_backend must be 'sklearn' or 'cpp', got {knn_backend}")

    use_cpp = (knn_backend == "cpp")
    cpp_params = None

    if use_cpp:
        if cpp_exe is None:
            raise ValueError("cpp_exe must be provided when knn_backend='cpp'")
        if cpp_data_file is None:
            raise ValueError("cpp_data_file must be provided when knn_backend='cpp'")

        # data_type for C++: if not explicitly given, use the same as Python
        cpp_data_type = (cpp_data_type or data_type).lower()

        extra_args = list(cpp_extra_args) if cpp_extra_args else []
        extra_args.extend(["-base_limit", str(n_samples)])

        cpp_params = {
            "exe_path": cpp_exe,
            "data_path": cpp_data_file,
            "data_type": cpp_data_type,
            "index_path": cpp_index_file,
            "method": cpp_knn_method,
            "extra_args": extra_args,
        }

        print("\n[build_nlsh_index] Using C++ backend for k-NN graph:")
        print(f"  exe_path   = {cpp_exe}")
        print(f"  data_path  = {cpp_data_file}")
        print(f"  data_type  = {cpp_data_type}")
        print(f"  index_path = {cpp_index_file}")
        print(f"  method     = {cpp_knn_method}")
        if extra_args:
            print(f"  extra_args = {extra_args}")

    edgecut, blocks = kahip_partition(
        X=X,
        k=k,
        nblocks=nblocks,
        imbalance=0.03,
        seed=1,
        metric="euclidean",
        mode=2,
        suppress_output=True,
        use_cpp=use_cpp,
        cpp_params=cpp_params,
    )
    print(f"Partition done. Edgecut = {edgecut}")

    blocks = np.array(blocks, dtype=np.int64)
    assert blocks.shape[0] == n_samples

    # Block sizes
    counts = Counter(blocks.tolist())
    print("\nBlock sizes:")
    for b in range(nblocks):
        print(f"  block {b:2d}: {counts.get(b, 0)} points")

    # 3) Train MLP
    X_t = torch.from_numpy(X)        # (n, d)
    y_t = torch.from_numpy(blocks)   # (n,)

    model = BlockMLP(
        input_dim=dim,
        num_blocks=nblocks,
        hidden_dims=hidden_dims,
    )

    print("\nTraining MLP to predict KaHIP blocks...")
    train_block_mlp(
        model,
        X_t,
        y_t,
        num_epochs=num_epochs,
        batch_size=batch_size,
        lr=lr,
    )

    # 4) Build inverted lists
    print("\nBuilding inverted lists...")
    inv_lists = build_inverted_lists(blocks, nblocks=nblocks)
    total_len = sum(len(lst) for lst in inv_lists)
    print(f"Total points in inverted lists: {total_len} (expected {n_samples})")
    for b in range(min(4, nblocks)):
        print(f"  Block {b}: {len(inv_lists[b])} points, first 10 indices: {inv_lists[b][:10]}")

    index = {
        "X": X,
        "blocks": blocks,
        "inv_lists": inv_lists,
        "model": model,
    }
    return index


def parse_args_build():
    parser = argparse.ArgumentParser(
        description="Build Neural LSH index (MNIST or SIFT subset)."
    )

    # Πού είναι τα data (για MNIST ή SIFT)
    parser.add_argument(
        "-d",
        "--data-root",
        type=str,
        default="./data",
        help="Dataset root directory (default: ./data)",
    )

    # Τύπος dataset
    parser.add_argument(
        "-type",
        "--data-type",
        type=str,
        default="mnist",
        help="Data type: 'mnist' or 'sift'.",
    )

    # Πόσα points από το dataset
    parser.add_argument(
        "--n",
        type=int,
        default=2000,
        help="Number of points to use from the dataset (subset).",
    )

    # k για k-NN graph
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="Number of neighbors k for k-NN graph (default: 10).",
    )

    # blocks (nblocks)
    parser.add_argument(
        "--blocks",
        type=int,
        default=16,
        help="Number of KaHIP blocks (default: 16).",
    )

    # MLP training params
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs for MLP training (default: 10).",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for MLP training (default: 256).",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate for MLP optimizer (default: 1e-3).",
    )

    parser.add_argument(
        "-i",
        "--index-dir",
        type=str,
        default="indices/nlsh_index",
        help="Directory to store the Neural LSH index.",
    )

    # ------------- NEW: choose k-NN backend -------------
    parser.add_argument(
        "--knn-backend",
        type=str,
        default="sklearn",
        choices=["sklearn", "cpp"],
        help="Backend for k-NN graph: 'sklearn' (exact) or 'cpp' (Project1 ANN).",
    )

    parser.add_argument(
        "--cpp-exe",
        type=str,
        default="../Software-Development-Project1/search",
        help="Path to C++ search executable (for knn-backend=cpp).",
    )

    parser.add_argument(
        "--cpp-data-file",
        type=str,
        default=None,
        help="Path to dataset file for C++ (e.g. MNIST idx3-ubyte or SIFT .fvecs).",
    )

    parser.add_argument(
        "--cpp-data-type",
        type=str,
        default=None,
        help="Data type for C++ (-type). If None, uses --data-type.",
    )

    parser.add_argument(
        "--cpp-index-file",
        type=str,
        default="indices/knn_graph_cpp.bin",
        help="Where C++ writes the binary k-NN graph (-i).",
    )

    parser.add_argument(
        "--cpp-knn-method",
        type=str,
        default="ivf",
        choices=["lsh", "cube", "ivf", "pq"],
        help="Which ANN method from Project1 to use to build k-NN graph.",
    )

    # Simple version: no extra args by default; you can extend if needed
    return parser.parse_args()


def main():
    args = parse_args_build()

    print("Building Neural LSH index with:")
    print(f"  data_root    = {args.data_root}")
    print(f"  data_type    = {args.data_type}")
    print(f"  n            = {args.n}")
    print(f"  k            = {args.k}")
    print(f"  blocks       = {args.blocks}")
    print(f"  epochs       = {args.epochs}")
    print(f"  batch        = {args.batch_size}")
    print(f"  lr           = {args.lr}")
    print(f"  out_dir      = {args.index_dir}")
    print(f"  knn_backend  = {args.knn_backend}")

    index = build_nlsh_index(
        data_root=args.data_root,
        data_type=args.data_type,
        n=args.n,
        k=args.k,
        nblocks=args.blocks,
        hidden_dims=(512, 256),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        knn_backend=args.knn_backend,
        cpp_exe=args.cpp_exe,
        cpp_data_file=args.cpp_data_file,
        cpp_data_type=args.cpp_data_type,
        cpp_index_file=args.cpp_index_file,
        cpp_knn_method=args.cpp_knn_method,
        cpp_extra_args=None,   # you can wire this later if you want
    )

    save_nlsh_index(index, args.index_dir)


if __name__ == "__main__":
    main()
