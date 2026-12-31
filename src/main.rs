use minigrad_rs::{dot, scaled_attention, Value};

fn main() {
    // 1. Verify scalar expression autograd (compared against PyTorch in tests/verify_pytorch_parity.py)
    let x = Value::new(1.75);
    let y = Value::new(-0.8);
    let z = x.mul(&y).add(&x.pow(2.0)).tanh();
    z.backward();

    // 2. Verify scaled dot-product self-attention forward & backward
    let q = vec![Value::new(0.6), Value::new(-0.4)];
    let k0 = vec![Value::new(0.8), Value::new(0.1)];
    let k1 = vec![Value::new(-0.2), Value::new(0.9)];
    let v0 = vec![Value::new(1.5), Value::new(-0.5)];
    let v1 = vec![Value::new(0.3), Value::new(2.0)];
    let (weights, ctx) = scaled_attention(&q, &[k0.clone(), k1.clone()], &[v0, v1]);
    let attn_loss = dot(&ctx, &[Value::new(1.0), Value::new(1.0)]);
    attn_loss.backward();

    // Print deterministic JSON for Python parity verifier
    println!(
        "{{\"z\":{:.10},\"dx\":{:.10},\"dy\":{:.10},\"attn_w0\":{:.10},\"attn_w1\":{:.10},\"attn_loss\":{:.10},\"dq0\":{:.10},\"dq1\":{:.10}}}",
        z.data(),
        x.grad(),
        y.grad(),
        weights[0].data(),
        weights[1].data(),
        attn_loss.data(),
        q[0].grad(),
        q[1].grad(),
    );
}
