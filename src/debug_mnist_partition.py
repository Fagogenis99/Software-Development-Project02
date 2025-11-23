import numpy as np
from collections import Counter

from src.utils.data_pars_from_libs import load_mnist
from src.graph.part_by_kahip import kahip_partition


def main():
    # 1) Load MNIST
    print("Loading MNIST...")
    X = load_mnist("./data", normalize=True)  # shape (60000, 784), values in [0,1]

    # Use a subset for speed in early experiments
    n = 2000
    X_sub = X[:n]
    print(f"Using subset of size n={n}, dimension d={X_sub.shape[1]}")

    # 2) Parameters for graph + KaHIP
    k = 10          # k-NN neighbors
    nblocks = 16    # number of partitions (buckets)

    print(f"Building partition with k={k}, nblocks={nblocks}...")
    edgecut, blocks = kahip_partition(
        X=X_sub,
        k=k,
        nblocks=nblocks,
        imbalance=0.03,
        seed=1,
        metric="euclidean",
        mode=2,             # STRONG
        suppress_output=True,
    )

    print(f"\nPartition done. Edgecut = {edgecut}")
    blocks = list(blocks)
    assert len(blocks) == n, "Length of blocks must match n"

    # 3) Show how many points per block
    counts = Counter(blocks)
    print("\nBlock sizes (how many points in each block):")
    for b in range(nblocks):
        print(f"  block {b:2d}: {counts.get(b, 0)} points")

    # 4) Show first few assignments to get a feeling
    print("\nFirst 20 block assignments:")
    print(blocks[:20])


if __name__ == "__main__":
    main()
