import torch
import torch.nn as nn

from hebbnet import adapt


def main():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 3))
    model = adapt(model, rank=4)

    x = torch.randn(1, 8)
    before = model(x)
    model.remember(x, label=2)
    after = model(x)

    print("before:", before.detach().round(decimals=3).tolist())
    print("after: ", after.detach().round(decimals=3).tolist())


if __name__ == "__main__":
    main()
