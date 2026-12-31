"""Verify exact numerical forward & backward gradient parity between MiniGrad-RS (Rust) and PyTorch."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import torch

BIN = Path(__file__).resolve().parent.parent / "target" / "release" / "minigrad_rs.exe"


def test_minigrad_rs_matches_pytorch_autograd():
    out = subprocess.check_output([str(BIN)], text=True).strip()
    rs = json.loads(out)

    # Scalar expression
    x = torch.tensor(1.75, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(-0.8, dtype=torch.float64, requires_grad=True)
    z = torch.tanh(x * y + x.pow(2.0))
    z.backward()
    assert abs(rs["z"] - z.item()) < 1e-8
    assert abs(rs["dx"] - x.grad.item()) < 1e-8
    assert abs(rs["dy"] - y.grad.item()) < 1e-8

    # Single-head scaled dot-product self-attention
    q = torch.tensor([0.6, -0.4], dtype=torch.float64, requires_grad=True)
    k = torch.tensor([[0.8, 0.1], [-0.2, 0.9]], dtype=torch.float64)
    v = torch.tensor([[1.5, -0.5], [0.3, 2.0]], dtype=torch.float64)
    logits = (k @ q) / (2.0 ** 0.5)
    w = torch.softmax(logits, dim=0)
    ctx = w @ v
    loss = ctx.sum()
    loss.backward()

    assert abs(rs["attn_w0"] - w[0].item()) < 1e-8
    assert abs(rs["attn_w1"] - w[1].item()) < 1e-8
    assert abs(rs["attn_loss"] - loss.item()) < 1e-8
    assert abs(rs["dq0"] - q.grad[0].item()) < 1e-8
    assert abs(rs["dq1"] - q.grad[1].item()) < 1e-8
