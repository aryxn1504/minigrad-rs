# MiniGrad-RS — Reverse-Mode Autograd & Self-Attention Engine in Rust

A zero-dependency **Rust** reverse-mode automatic differentiation (`Value`, topological DAG, `backward()`) and **single-head scaled dot-product self-attention** engine verified for **`< 1e-8` numerical gradient parity against PyTorch (`torch.float64`)**.

```bash
cargo test --release
cargo build --release
pytest tests/verify_pytorch_parity.py -v
```
