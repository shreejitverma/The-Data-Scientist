"""Numbers quoted in 06-Recurrent-Networks-LSTM-and-GRU.md.

Run from this folder: python recurrent_networks_lstm_and_gru.py
"""

from __future__ import annotations

import torch
from torch import nn

torch.set_num_threads(1)


def example_1_parameter_counts() -> None:
    d, h = 10, 32
    counts = {
        name: sum(p.numel() for p in cls(d, h).parameters())
        for name, cls in [("RNN", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)]
    }
    bi = sum(p.numel() for p in nn.LSTM(d, h, bidirectional=True).parameters())
    print(f"ex1 d={d} h={h}: " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))
    print(f"ex1 bidirectional LSTM={bi:,}")
    assert counts["RNN"] == h * (d + h + 2) == 1408
    assert counts["GRU"] == 3 * counts["RNN"] == 4224
    assert counts["LSTM"] == 4 * counts["RNN"] == 5632
    assert bi == 2 * counts["LSTM"]


def example_2_gradient_through_time() -> None:
    """Gradient of h_T with respect to h_0 is a product of T Jacobians."""
    torch.manual_seed(0)
    n = 32
    Q, _ = torch.linalg.qr(torch.randn(n, n))  # orthogonal: all singular values 1
    rows = {}
    for rho in (0.9, 1.0, 1.1):
        W = rho * Q
        for T in (10, 50):
            # For a linear RNN, d h_T / d h_0 = W^T, whose singular values are all rho^T.
            jac_norm = torch.linalg.matrix_norm(torch.linalg.matrix_power(W, T), ord=2).item()
            rows[(rho, T)] = jac_norm
        print(
            f"ex2 linear RNN rho={rho}: ||dh_T/dh_0||_2 at T=10 {rows[(rho, 10)]:.3g}, "
            f"T=50 {rows[(rho, 50)]:.3g}"
        )
    assert abs(rows[(0.9, 50)] - 0.9**50) < 1e-6 and round(rows[(0.9, 50)], 5) == 0.00515
    assert abs(rows[(1.1, 50)] - 1.1**50) / 1.1**50 < 1e-4 and round(rows[(1.1, 50)]) == 117
    assert abs(rows[(1.0, 50)] - 1.0) < 1e-4 and abs(rows[(1.0, 10)] - 1.0) < 1e-4
    assert abs(rows[(0.9, 10)] - 0.9**10) < 1e-6 and round(rows[(0.9, 10)], 3) == 0.349
    assert abs(rows[(1.1, 10)] - 1.1**10) < 1e-4 and round(rows[(1.1, 10)], 2) == 2.59


def input_gradient_profile(model: nn.Module, T: int = 100, d: int = 1) -> list[float]:
    """|d h_T / d x_t| for each t, averaged over a batch of random inputs."""
    x = torch.randn(64, T, d, requires_grad=True, generator=torch.Generator().manual_seed(1))
    out, _ = model(x)
    out[:, -1].sum().backward()
    return x.grad.abs().mean(dim=(0, 2)).tolist()


def example_3_rnn_vs_lstm_gradient() -> None:
    """At initialization, how much does the last state depend on inputs far in the past?"""
    res = {}
    for name, cls in [("RNN (tanh)", nn.RNN), ("GRU", nn.GRU), ("LSTM", nn.LSTM)]:
        torch.manual_seed(0)
        prof = input_gradient_profile(cls(1, 32, batch_first=True))
        res[name] = prof[-1], prof[-21], prof[0]
        print(
            f"ex3 {name:10s} |dh_T/dx_t| at lag 0={prof[-1]:.2e} lag 20={prof[-21]:.2e} "
            f"lag 99={prof[0]:.2e}"
        )
    for name, (lag0, _, lag99) in res.items():
        assert lag99 / lag0 < 1e-15, f"{name}: at default init every cell forgets"
    # Products of 100 float32 Jacobians: compare relative to the reference, not digit by digit.
    assert abs(res["RNN (tanh)"][2] / 1.22e-22 - 1) < 0.05
    assert abs(res["LSTM"][2] / 2.02e-21 - 1) < 0.05
    ref = {
        "RNN (tanh)": (2.58e-1, 2.81e-5, 1.22e-22),
        "GRU": (1.40e-1, 4.51e-6, 3.82e-20),
        "LSTM": (1.10e-1, 2.64e-6, 2.02e-21),
    }
    assert all(
        abs(g / r - 1) < 0.05 for k, v in ref.items() for g, r in zip(res[k], v, strict=True)
    )


def example_4_forget_gate_bias() -> None:
    """The LSTM's cell path is a product of forget gates: bias them open and memory lasts."""
    ratios, sigmas = {}, {}
    for fb in (0.0, 1.0, 3.0, 5.0):
        torch.manual_seed(0)
        lstm = nn.LSTM(1, 32, batch_first=True)
        with torch.no_grad():  # gate order in PyTorch: input, forget, cell, output
            lstm.bias_ih_l0[32:64] = fb
            lstm.bias_hh_l0[32:64] = 0.0
        prof = input_gradient_profile(lstm)
        ratios[fb] = prof[0] / prof[-1]
        f = sigmas[fb] = torch.sigmoid(torch.tensor(fb)).item()
        print(
            f"ex4 forget bias={fb:.0f} sigmoid={f:.4f} f^99={f**99:.1e} "
            f"gradient ratio lag 99 / lag 0={ratios[fb]:.1e}"
        )
    ref = {0.0: 6.69e-20, 1.0: 5.54e-07, 3.0: 0.244, 5.0: 2.08}
    assert all(abs(ratios[fb] / r - 1) < 0.05 for fb, r in ref.items())
    assert ratios[0.0] < ratios[1.0] < ratios[3.0] < ratios[5.0]
    assert [round(f, 4) for f in sigmas.values()] == [0.5, 0.7311, 0.9526, 0.9933]


def example_5_bidirectional_leakage() -> None:
    """A bidirectional RNN's output at step t depends on future inputs."""
    torch.manual_seed(0)
    x = torch.randn(1, 10, 1, requires_grad=True)
    res, width = {}, {}
    for bi in (False, True):
        rnn = nn.GRU(1, 8, batch_first=True, bidirectional=bi)
        out, _ = rnn(x)
        (g,) = torch.autograd.grad(out[0, 2].sum(), x)
        res[bi] = g[0, 5:, 0].abs().sum().item()
        width[bi] = out.shape[-1]
        print(
            f"ex5 bidirectional={bi!s:5s} output shape={tuple(out.shape)} "
            f"|d out_2 / d x_(5..9)|={res[bi]:.3g}"
        )
    assert res[False] == 0.0 and abs(res[True] - 0.273) < 0.005
    assert width == {False: 8, True: 16}


class Seq2Seq(nn.Module):
    """GRU encoder-decoder: the encoder's final state is the only bridge to the decoder."""

    def __init__(self, vocab: int = 10, emb: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab + 1, emb)  # last index = start-of-sequence token
        self.enc = nn.GRU(emb, hidden, batch_first=True)
        self.dec = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab)
        self.sos = vocab

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        _, h = self.enc(self.emb(src))
        start = torch.full((len(src), 1), self.sos, dtype=torch.long)
        dec_in = torch.cat([start, tgt[:, :-1]], dim=1)  # teacher forcing
        out, _ = self.dec(self.emb(dec_in), h)
        return self.out(out)

    @torch.no_grad()
    def generate(self, src: torch.Tensor) -> torch.Tensor:
        _, h = self.enc(self.emb(src))
        tok = torch.full((len(src), 1), self.sos, dtype=torch.long)
        outs = []
        for _ in range(src.shape[1]):
            o, h = self.dec(self.emb(tok), h)
            tok = self.out(o).argmax(-1)
            outs.append(tok)
        return torch.cat(outs, dim=1)


def example_6_seq2seq_reverse() -> None:
    """Learn to reverse digit sequences; accuracy falls with length (one-vector bottleneck)."""
    res = {}
    for L in (5, 15):
        torch.manual_seed(0)
        model = Seq2Seq()
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)
        g = torch.Generator().manual_seed(0)
        for _ in range(1500):
            src = torch.randint(0, 10, (128, L), generator=g)
            tgt = src.flip(1)
            opt.zero_grad()
            nn.functional.cross_entropy(model(src, tgt).reshape(-1, 10), tgt.reshape(-1)).backward()
            opt.step()
        src = torch.randint(0, 10, (1000, L), generator=torch.Generator().manual_seed(7))
        pred = model.generate(src)
        token_acc = (pred == src.flip(1)).float().mean().item()
        seq_acc = (pred == src.flip(1)).all(1).float().mean().item()
        res[L] = (token_acc, seq_acc)
        print(
            f"ex6 reverse length {L:2d}: token accuracy={token_acc:.3f} "
            f"sequence accuracy={seq_acc:.3f}"
        )
    # Trained accuracies move across platforms (length 5: 0.987/0.966 macOS, 0.999/0.996 Linux),
    # so assert the lesson: length 5 is nearly solved, length 15 gets almost no sequence right.
    assert abs(res[5][0] - 0.99) < 0.03 and res[5][1] > 0.9
    assert abs(res[15][0] - 0.42) < 0.03 and res[15][1] < 0.05
    assert res[15][0] < res[5][0] - 0.4


if __name__ == "__main__":
    example_1_parameter_counts()
    example_2_gradient_through_time()
    example_3_rnn_vs_lstm_gradient()
    example_4_forget_gate_bias()
    example_5_bidirectional_leakage()
    example_6_seq2seq_reverse()
