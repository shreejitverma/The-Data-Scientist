"""Numbers quoted in 05-Convolutional-Neural-Networks.md.

Run from this folder: python convolutional_neural_networks.py
"""

from __future__ import annotations

import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

torch.set_num_threads(1)


def out_size(n: int, k: int, p: int = 0, s: int = 1, d: int = 1) -> int:
    return (n + 2 * p - d * (k - 1) - 1) // s + 1


def example_1_output_size() -> None:
    configs = [  # (n, k, p, s, d)
        (32, 3, 1, 1, 1),
        (32, 3, 0, 2, 1),
        (32, 5, 2, 2, 1),
        (32, 3, 2, 1, 2),
        (28, 5, 0, 1, 1),
        (224, 7, 3, 2, 1),
    ]
    for n, k, p, s, d in configs:
        conv = nn.Conv2d(1, 1, k, stride=s, padding=p, dilation=d)
        got = conv(torch.zeros(1, 1, n, n)).shape[-1]
        print(f"ex1 n={n} k={k} p={p} s={s} d={d}: formula={out_size(n, k, p, s, d)} torch={got}")
        assert got == out_size(n, k, p, s, d)
    assert [out_size(*c) for c in configs] == [32, 15, 16, 32, 24, 112]


def example_2_weight_sharing() -> None:
    """Parameters of a 3x3 conv versus a dense layer with the same input and output shapes."""
    conv = nn.Conv2d(3, 64, 3, padding=1)
    conv_params = sum(p.numel() for p in conv.parameters())
    dense_params = (3 * 32 * 32) * (64 * 32 * 32) + 64 * 32 * 32
    print(f"ex2 conv 3->64 3x3 params={conv_params:,}; equivalent dense layer={dense_params:,}")
    assert conv_params == 3 * 64 * 9 + 64 == 1792
    assert dense_params == 201_392_128

    # Translation equivariance: shifting the input shifts the output (circular padding = exact).
    torch.manual_seed(0)
    c = nn.Conv2d(1, 4, 3, padding=1, padding_mode="circular")
    x = torch.randn(1, 1, 16, 16)
    shifted_then_conv = c(torch.roll(x, shifts=(2, 3), dims=(2, 3)))
    conv_then_shifted = torch.roll(c(x), shifts=(2, 3), dims=(2, 3))
    err = (shifted_then_conv - conv_then_shifted).abs().max().item()
    print(f"ex2 max |conv(shift(x)) - shift(conv(x))|={err:.1e}")
    assert err < 1e-6


def receptive_field(layers: list[tuple[int, int, int]]) -> int:
    """layers: (kernel, stride, dilation). r_l = r_{l-1} + (k_eff - 1) * jump_{l-1}."""
    r, jump = 1, 1
    for k, s, d in layers:
        r += (d * (k - 1)) * jump
        jump *= s
    return r


def empirical_rf(modules: list[nn.Module], n: int = 64) -> int:
    """Width of the input region with nonzero gradient for the center output unit."""
    net = nn.Sequential(*modules)
    for m in net.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.zeros_(m.bias)
    x = torch.ones(1, 1, n, n, requires_grad=True)
    y = net(x)
    h = y.shape[-1] // 2
    y[0, 0, h, h].backward()
    cols = (x.grad[0, 0].abs().sum(0) > 0).nonzero().flatten()
    return int(cols.max() - cols.min() + 1)


def example_3_receptive_field() -> None:
    stacks = {
        "three 3x3 convs": (
            [(3, 1, 1)] * 3,
            [nn.Conv2d(1, 1, 3, padding=1) for _ in range(3)],
        ),
        "3x3 conv, 2x2 pool, 3x3 conv": (
            [(3, 1, 1), (2, 2, 1), (3, 1, 1)],
            [nn.Conv2d(1, 1, 3, padding=1), nn.AvgPool2d(2), nn.Conv2d(1, 1, 3, padding=1)],
        ),
        "3x3 convs dilation 1, 2, 4": (
            [(3, 1, 1), (3, 1, 2), (3, 1, 4)],
            [nn.Conv2d(1, 1, 3, padding=d, dilation=d) for d in (1, 2, 4)],
        ),
        "VGG block x2 (conv,conv,pool)x2": (
            [(3, 1, 1), (3, 1, 1), (2, 2, 1)] * 2,
            [nn.Conv2d(1, 1, 3, padding=1), nn.Conv2d(1, 1, 3, padding=1), nn.AvgPool2d(2)] * 2,
        ),
    }
    got = {}
    for name, (spec, mods) in stacks.items():
        formula, emp = receptive_field(spec), empirical_rf(mods)
        got[name] = formula
        print(f"ex3 {name:31s} receptive field formula={formula} measured={emp}")
        assert formula == emp
    assert list(got.values()) == [7, 8, 15, 16]


def digits():
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X / 16.0, y, test_size=0.3, random_state=0, stratify=y
    )
    f = lambda a: torch.tensor(a, dtype=torch.float32).view(-1, 1, 8, 8)  # noqa: E731
    return f(X_tr), f(X_te), torch.tensor(y_tr), torch.tensor(y_te)


def shift_all(X: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    padded = nn.functional.pad(X, (1, 1, 1, 1))
    return padded[:, :, 1 + dy : 9 + dy, 1 + dx : 9 + dx]


def small_cnn() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 2 * 2, 10),
    )


def small_mlp() -> nn.Module:
    return nn.Sequential(nn.Flatten(), nn.Linear(64, 90), nn.ReLU(), nn.Linear(90, 10))


def fit(model: nn.Module, X, y, epochs: int = 60, seed: int = 0) -> nn.Module:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            nn.functional.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
    return model


def accuracy(model: nn.Module, X, y) -> float:
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def example_4_cnn_vs_mlp() -> None:
    X_tr, X_te, y_tr, y_te = digits()
    assert (len(X_tr), len(X_te)) == (1257, 540)
    shifted = [shift_all(X_te, dy, dx) for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]]
    res = {}
    for name, build in [("MLP", small_mlp), ("CNN", small_cnn)]:
        torch.manual_seed(0)
        model = fit(build(), X_tr, y_tr)
        n_params = sum(p.numel() for p in model.parameters())
        clean = accuracy(model, X_te, y_te)
        moved = sum(accuracy(model, Xs, y_te) for Xs in shifted) / len(shifted)
        res[name] = (n_params, clean, moved)
        print(
            f"ex4 {name} params={n_params} test acc={clean:.3f} one-pixel-shifted acc={moved:.3f}"
        )
    assert res["MLP"][0] == 6760 and res["CNN"][0] == 6090
    assert res["CNN"][2] > res["MLP"][2] + 0.15, "CNN far more robust to a one-pixel shift"
    # On centered digits the two are within about a point (6 of 540 images), too close to
    # assert an order that must hold on every platform.
    assert abs(res["CNN"][1] - res["MLP"][1]) < 0.03, "about as good on centered digits"
    # Trained accuracies shift across platforms (shifted CNN 0.686 on macOS, 0.687 on Linux).
    assert abs(res["MLP"][1] - 0.98) < 0.01 and abs(res["CNN"][1] - 0.99) < 0.01
    assert abs(res["MLP"][2] - 0.46) < 0.02 and abs(res["CNN"][2] - 0.69) < 0.02


class Block(nn.Module):
    def __init__(self, width: int, residual: bool) -> None:
        super().__init__()
        self.lin, self.residual = nn.Linear(width, width), residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.lin(x))
        return x + out if self.residual else out


def deep_net(depth: int, residual: bool, width: int = 64) -> nn.Module:
    layers: list[nn.Module] = [nn.Flatten(), nn.Linear(64, width)]
    layers += [Block(width, residual) for _ in range(depth)]
    layers += [nn.Linear(width, 10)]
    return nn.Sequential(*layers)


def example_5_residuals() -> None:
    """Gradient reaching the first block at initialization, and trainability, at depth 50."""
    X_tr, X_te, y_tr, y_te = digits()
    res = {}
    for residual in (False, True):
        torch.manual_seed(0)
        net = deep_net(50, residual)
        nn.functional.cross_entropy(net(X_tr), y_tr).backward()
        first = net[2].lin.weight.grad.norm().item()
        last = net[51].lin.weight.grad.norm().item()
        torch.manual_seed(0)
        net = fit(deep_net(50, residual), X_tr, y_tr, epochs=15)
        acc = accuracy(net, X_te, y_te)
        res[residual] = (first, last, acc)
        kind = "residual" if residual else "plain"
        print(
            f"ex5 {kind:8s} depth 50: grad norm first block={first:.2e} last block={last:.2e} "
            f"test acc after 15 epochs={acc:.3f}"
        )
    assert res[False][0] < 1e-6 * res[False][1], "plain stack: gradient vanishes"
    assert res[True][0] > 0.1 * res[True][1], "residual stack: gradient reaches the bottom"
    assert res[False][2] < 0.2 and res[True][2] > 0.9
    # Gradient norms at initialization: within 2 percent of the quoted values on every platform.
    for got, ref in [(res[False][0], 4.8e-20), (res[False][1], 2.6e-3)]:
        assert abs(got / ref - 1) < 0.02
    for got, ref in [(res[True][0], 8.8e3), (res[True][1], 6.0e4)]:
        assert abs(got / ref - 1) < 0.02
    assert abs(res[True][0] / res[True][1] - 0.15) < 0.01
    # Trained accuracies shift across platforms (residual 0.948 on macOS, 0.956 on Linux).
    assert abs(res[False][2] - 0.10) < 0.02 and abs(res[True][2] - 0.95) < 0.03


def lenet5() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 6, 5, padding=2),
        nn.Tanh(),
        nn.AvgPool2d(2),
        nn.Conv2d(6, 16, 5),
        nn.Tanh(),
        nn.AvgPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 5 * 5, 120),
        nn.Tanh(),
        nn.Linear(120, 84),
        nn.Tanh(),
        nn.Linear(84, 10),
    )


def alexnet() -> nn.Module:
    """The single-tower AlexNet variant used by torchvision."""
    return nn.Sequential(
        nn.Conv2d(3, 64, 11, 4, 2),
        nn.ReLU(),
        nn.MaxPool2d(3, 2),
        nn.Conv2d(64, 192, 5, padding=2),
        nn.ReLU(),
        nn.MaxPool2d(3, 2),
        nn.Conv2d(192, 384, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(384, 256, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(256, 256, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(3, 2),
        nn.AdaptiveAvgPool2d(6),
        nn.Flatten(),
        nn.Dropout(),
        nn.Linear(256 * 6 * 6, 4096),
        nn.ReLU(),
        nn.Dropout(),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Linear(4096, 1000),
    )


def vgg16() -> nn.Module:
    cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
    layers: list[nn.Module] = []
    c = 3
    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(2))
        else:
            layers += [nn.Conv2d(c, v, 3, padding=1), nn.ReLU()]
            c = v
    layers += [
        nn.Flatten(),
        nn.Linear(512 * 7 * 7, 4096),
        nn.ReLU(),
        nn.Linear(4096, 4096),
        nn.ReLU(),
        nn.Linear(4096, 1000),
    ]
    return nn.Sequential(*layers)


class BasicBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.down = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))
            if stride != 1 or c_in != c_out
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.relu(self.bn1(self.conv1(x)))
        return torch.relu(self.bn2(self.conv2(out)) + self.down(x))


def resnet18() -> nn.Module:
    layers: list[nn.Module] = [
        nn.Conv2d(3, 64, 7, 2, 3, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(3, 2, 1),
    ]
    c = 64
    for c_out, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
        layers += [BasicBlock(c, c_out, stride), BasicBlock(c_out, c_out, 1)]
        c = c_out
    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1000)]
    return nn.Sequential(*layers)


def example_6_architectures() -> None:
    """Parameter counts, built on the meta device so nothing is allocated."""
    with torch.device("meta"):
        counts = {
            "LeNet-5": sum(p.numel() for p in lenet5().parameters()),
            "AlexNet": sum(p.numel() for p in alexnet().parameters()),
            "VGG-16": sum(p.numel() for p in vgg16().parameters()),
            "ResNet-18": sum(p.numel() for p in resnet18().parameters()),
        }
        vgg = vgg16()
        fc = sum(p.numel() for m in vgg if isinstance(m, nn.Linear) for p in m.parameters())
    for name, n in counts.items():
        print(f"ex6 {name:9s} parameters={n:,}")
    print(f"ex6 VGG-16 share of parameters in fully connected layers={fc / counts['VGG-16']:.1%}")
    assert counts == {
        "LeNet-5": 61_706,
        "AlexNet": 61_100_840,
        "VGG-16": 138_357_544,
        "ResNet-18": 11_689_512,
    }
    print(f"ex6 VGG-16 / ResNet-18 parameters={counts['VGG-16'] / counts['ResNet-18']:.1f}")
    assert round(counts["VGG-16"] / counts["ResNet-18"], 1) == 11.8
    assert round(fc / counts["VGG-16"], 3) == 0.894

    with torch.no_grad():
        shape = tuple(lenet5()(torch.zeros(1, 1, 28, 28)).shape)
        rshape = tuple(resnet18().eval()(torch.zeros(1, 3, 64, 64)).shape)
    assert shape == (1, 10) and rshape == (1, 1000)


if __name__ == "__main__":
    example_1_output_size()
    example_2_weight_sharing()
    example_3_receptive_field()
    example_4_cnn_vs_mlp()
    example_5_residuals()
    example_6_architectures()
