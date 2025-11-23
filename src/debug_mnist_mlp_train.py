import numpy as np
import torch
from collections import Counter

from src.utils.data_pars_from_libs import load_mnist
from src.graph.part_by_kahip import kahip_partition
from src.models.mlp import BlockMLP, train_block_mlp


def main():
    # 1) Load MNIST
    print("Loading MNIST...")
    X = load_mnist("./data", normalize=True)  # (60000, 784), [0,1]

    # Use a subset for faster experimentation
    n = 2000
    X_sub = X[:n]
    print(f"Using subset of size n={n}, dim={X_sub.shape[1]}")

    # 2) Compute KaHIP blocks
    k = 10
    nblocks = 16

    print(f"Running KaHIP partition: k={k}, nblocks={nblocks}...")
    edgecut, blocks = kahip_partition(
        X=X_sub,
        k=k,
        nblocks=nblocks,
        imbalance=0.03,
        seed=1,
        metric="euclidean",
        mode=2,
        suppress_output=True,
    )
    print(f"Partition done. Edgecut = {edgecut}")

    blocks = np.array(blocks, dtype=np.int64)  # shape (n,)
    assert blocks.shape[0] == n

    # Show block distribution
    counts = Counter(blocks.tolist())
    print("\nBlock sizes:")
    for b in range(nblocks):
        print(f"  block {b:2d}: {counts.get(b, 0)} points")

    # 3) Prepare tensors for training
    # X_sub is numpy (n, d) float32; blocks is int64
    X_t = torch.from_numpy(X_sub)          # (n, 784), float32
    y_t = torch.from_numpy(blocks)         # (n,), int64

    # 4) Create model
    input_dim = X_sub.shape[1]
    model = BlockMLP(
        input_dim=input_dim,
        num_blocks=nblocks,
        hidden_dims=(512, 256),
    )

    print("\nModel:")
    print(model)

    # 5) Train model on (X_sub, blocks)
    print("\nTraining MLP to predict KaHIP blocks...")
    train_block_mlp(
        model,
        X_t,
        y_t,
        num_epochs=10,
        batch_size=256,
        lr=1e-3,
    )


if __name__ == "__main__":
    main()
