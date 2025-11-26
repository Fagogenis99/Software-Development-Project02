import numpy as np
import torch
from pathlib import Path
import pickle
import argparse

from collections import Counter
from typing import List, Dict, Any, Sequence

from src.utils.data_pars_from_libs import load_mnist
# from src.utils.data_pars_from_libs import load_dataset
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

    Parameters
    ----------
    blocks : np.ndarray, shape (n,)
        Block assignment for each point, values in {0, ..., nblocks-1}.
    nblocks : int
        Number of blocks.

    Returns
    -------
    inv_lists : List[List[int]]
        inv_lists[b] = list of indices i such that blocks[i] == b.
    """
    inv_lists: List[List[int]] = [[] for _ in range(nblocks)]
    n = blocks.shape[0]

    for i in range(n):
        b = int(blocks[i])
        inv_lists[b].append(i)

    return inv_lists


def build_nlsh_index_mnist(
    data_root: str = "./data",
    n: int = 2000,
    k: int = 10,
    nblocks: int = 16,
    hidden_dims: Sequence[int] = (512, 256),
    num_epochs: int = 10,
    batch_size: int = 256,
    lr: float = 1e-3,
) -> Dict[str, Any]:
    """
    Build a first Neural LSH index on a subset of MNIST.

    Steps:
      1) Load MNIST and keep first n points.
      2) Compute KaHIP partition (blocks).
      3) Train BlockMLP to predict blocks from x.
      4) Build inverted lists (block -> list of indices).

    Parameters
    ----------
    n : int
        Number of MNIST samples to use (subset).
    k : int
        Number of neighbors in k-NN graph (used inside KaHIP pipeline).
    nblocks : int
        Number of KaHIP blocks (classes for MLP).
    hidden_dims : Sequence[int]
        Hidden layer sizes for the MLP.
    num_epochs : int
        Training epochs for the MLP.
    batch_size : int
        Batch size for training.
    lr : float
        Learning rate.

    Returns
    -------
    index : Dict[str, Any]
        A dictionary containing:
          - "X": np.ndarray of shape (n, d), the vectors.
          - "blocks": np.ndarray of shape (n,), block assignments.
          - "inv_lists": List[List[int]], inverted lists per block.
          - "model": trained BlockMLP instance.
    """
    # 1) Load MNIST subset
    print(f"Loading MNIST from {data_root}...")
    X = load_mnist(data_root, normalize=True)  # (60000, 784), [0,1]
    X = X[:n]
    n_samples, dim = X.shape
    print(f"Using subset: n={n_samples}, dim={dim}")

    # 2) KaHIP partition
    print(f"\nRunning KaHIP partition with k={k}, nblocks={nblocks}...")
    edgecut, blocks = kahip_partition(
        X=X,
        k=k,
        nblocks=nblocks,
        imbalance=0.03,
        seed=1,
        metric="euclidean",
        mode=2,
        suppress_output=True,
    )
    print(f"Partition done. Edgecut = {edgecut}")

    blocks = np.array(blocks, dtype=np.int64)
    assert blocks.shape[0] == n_samples

    # Show block distribution
    counts = Counter(blocks.tolist())
    print("\nBlock sizes:")
    for b in range(nblocks):
        print(f"  block {b:2d}: {counts.get(b, 0)} points")

    # 3) Prepare PyTorch tensors and train MLP
    X_t = torch.from_numpy(X)        # (n, d), float32
    y_t = torch.from_numpy(blocks)   # (n,), int64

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

    # Sanity check: total length of lists should be n_samples
    total_len = sum(len(lst) for lst in inv_lists)
    print(f"Total points in inverted lists: {total_len} (expected {n_samples})")

    # Show a few example block contents
    for b in range(min(4, nblocks)):
        print(f"  Block {b}: {len(inv_lists[b])} points, first 10 indices: {inv_lists[b][:10]}")

    # Pack everything into a dictionary (later we can save these to disk)
    index = {
        "X": X,
        "blocks": blocks,
        "inv_lists": inv_lists,
        "model": model,
    }
    return index


def parse_args_build():
    parser = argparse.ArgumentParser(
        description="Build Neural LSH index (demo: MNIST subset)."
    )

    # Πού βρίσκεται / θα κατέβει το dataset
    parser.add_argument(
        "-d",
        "--data-root",
        type=str,
        default="./data",
        help="Root directory where the dataset (MNIST) is stored/downloaded (default: ./data)",
    )

    # Που θα σωθεί το index
    parser.add_argument(
        "-i",
        "--index-dir",
        type=str,
        default="indices/mnist_nlsh",
        help="Directory to store the Neural LSH index (default: indices/mnist_nlsh)",
    )

    # Τύπος dataset (προς το παρόν μόνο mnist demo)
    parser.add_argument(
        "-type",
        "--data-type",
        type=str,
        default="mnist",
        help="Data type (currently only 'mnist' demo is implemented).",
    )

    # Πόσα points από το dataset
    parser.add_argument(
        "--n",
        type=int,
        default=2000,
        help="Number of points to use from the dataset (MNIST demo).",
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

    return parser.parse_args()


def main():
    args = parse_args_build()

    if args.data_type != "mnist":
        raise NotImplementedError(
            f"Currently only 'mnist' demo is implemented, got type={args.data_type}"
        )

    print("Building Neural LSH index (MNIST demo) with:")
    print(f"  data_root = {args.data_root}")
    print(f"  n       = {args.n}")
    print(f"  k       = {args.k}")
    print(f"  blocks  = {args.blocks}")
    print(f"  epochs  = {args.epochs}")
    print(f"  batch   = {args.batch_size}")
    print(f"  lr      = {args.lr}")
    print(f"  out_dir = {args.index_dir}")


    index = build_nlsh_index_mnist(
        data_root=args.data_root,
        n=args.n,
        k=args.k,
        nblocks=args.blocks,
        hidden_dims=(512, 256),
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
    )

    save_nlsh_index(index, args.index_dir)


if __name__ == "__main__":
    main()
