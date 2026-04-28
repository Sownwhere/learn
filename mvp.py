import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class DynamicLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.1)
        self.bias = nn.Parameter(torch.zeros(out_features))

        # 结构变量（mask）
        self.mask = nn.Parameter(torch.zeros(out_features, in_features))

    def forward(self, x):
        m = torch.sigmoid(self.mask)  # (0,1)
        effective_weight = self.weight * m
        return F.linear(x, effective_weight, self.bias)


class DynamicMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = DynamicLinear(784, 256)
        self.fc2 = DynamicLinear(256, 128)
        self.fc3 = DynamicLinear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


@torch.no_grad()
def update_structure(model, alpha=0.01, beta=0.001):
    """
    alpha: growth strength
    beta: decay
    """
    for layer in model.modules():
        if isinstance(layer, DynamicLinear):
            # 获取激活（近似，用权重梯度代替 activity）
            if layer.weight.grad is None:
                continue

            grad = layer.weight.grad

            # Hebbian-like: |grad|
            activity = torch.abs(grad)

            # 更新 mask
            layer.mask += alpha * activity
            layer.mask -= beta * torch.sigmoid(layer.mask)


@torch.no_grad()
def prune(model, threshold=0.05):
    for layer in model.modules():
        if isinstance(layer, DynamicLinear):
            m = torch.sigmoid(layer.mask)
            # 小于阈值 → 强制为0
            layer.mask[m < threshold] = -10.0  # sigmoid(-10)≈0


def train_one_epoch(model, dataloader, optimizer, device, l1_lambda=1e-4):
    model.train()

    total_loss = 0.0
    total_samples = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        out = model(x)

        loss = F.cross_entropy(out, y)

        # 稀疏正则（关键）
        l1_reg = 0.0
        for layer in model.modules():
            if isinstance(layer, DynamicLinear):
                l1_reg += torch.sum(torch.sigmoid(layer.mask))

        loss = loss + l1_lambda * l1_reg
        loss.backward()
        optimizer.step()

        # 结构更新
        update_structure(model)

        batch_size = x.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    # 每个 epoch prune 一次
    prune(model)

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()

    correct = 0
    total = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        pred = torch.argmax(logits, dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

    return correct / max(total, 1)


def get_dataloaders(batch_size=128):
    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


def main():
    epochs = 10
    lr = 1e-3
    batch_size = 128
    l1_lambda = 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DynamicMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader, test_loader = get_dataloaders(batch_size=batch_size)

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            l1_lambda=l1_lambda,
        )
        test_acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | test_acc={test_acc:.4f}")

    torch.save(model.state_dict(), "dynamic_mlp_mnist.pt")
    print("Training finished. Model saved to dynamic_mlp_mnist.pt")


if __name__ == "__main__":
    main()