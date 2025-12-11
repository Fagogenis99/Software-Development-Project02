import torch
import torch.nn as nn
from typing import Sequence, Optional


class BlockMLP(nn.Module):
    # A simple MLP that maps R^d -> R^B,
    # where B = number of blocks (partitions from KaHIP).

    # Usage:
    #     model = BlockMLP(input_dim=784, num_blocks=16, hidden_dims=(512, 256))
    #     logits = model(x)  # x shape: (batch_size, 784)

    def __init__(
        self,
        input_dim: int,
        num_blocks: int,
        hidden_dims: Sequence[int] = (512, 256),
    ):
        super().__init__()

        layers = []
        last_dim = input_dim

        for h in hidden_dims:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(last_dim, num_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        # x: (batch_size, input_dim)
        # returns: logits (batch_size, num_blocks)
        h = self.feature_extractor(x)
        logits = self.classifier(h)
        return logits


def train_block_mlp(
    model: BlockMLP,
    X: torch.Tensor,
    y: torch.Tensor,
    num_epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
):
    # Simple training loop for BlockMLP on (X, y).

    # Parameters
    # ----------
    # model : BlockMLP
    #     The MLP model to train.
    # X : torch.Tensor
    #     Training data, shape (n_samples, input_dim), float32.
    # y : torch.Tensor
    #     Block labels, shape (n_samples,), int64 (long).
    # num_epochs : int
    #     Number of training epochs.
    # batch_size : int
    #     Batch size for SGD.
    # lr : float
    #     Learning rate.
    # device : torch.device or None
    #     If None, use CUDA if available, else CPU.

    # Returns
    # -------
    # model : BlockMLP
    #     The trained model (in-place but returned for convenience).
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)

    # Ensure dtypes are correct
    X = X.to(torch.float32)
    y = y.to(torch.long)

    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    n_samples = X.shape[0]

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_correct = 0

        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()
            logits = model(xb)              # (batch_size, num_blocks)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == yb).sum().item()

        avg_loss = total_loss / n_samples
        acc = total_correct / n_samples
        print(f"Epoch {epoch+1}: loss={avg_loss:.4f}, acc={acc:.4f}")

    return model


if __name__ == "__main__":
    # Tiny self-test with random data just to check shapes / runtime.

    torch.manual_seed(0)

    n_samples = 100
    input_dim = 20
    num_blocks = 4

    X = torch.randn(n_samples, input_dim)
    # Random "labels" in [0, num_blocks-1]
    y = torch.randint(low=0, high=num_blocks, size=(n_samples,))

    model = BlockMLP(input_dim=input_dim, num_blocks=num_blocks, hidden_dims=(32, 16))
    print(model)

    train_block_mlp(
        model,
        X,
        y,
        num_epochs=3,
        batch_size=16,
        lr=1e-2,
    )
