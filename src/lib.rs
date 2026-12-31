use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;

#[derive(Clone, Copy)]
enum Op {
    Leaf,
    Add,
    Mul,
    Tanh,
    Exp,
    Relu,
    Pow(f64),
    Div,
}

struct NodeData {
    val: f64,
    grad: f64,
    op: Op,
    parents: Vec<Value>,
}

#[derive(Clone)]
pub struct Value(Rc<RefCell<NodeData>>);

impl Value {
    pub fn new(val: f64) -> Self {
        Self(Rc::new(RefCell::new(NodeData {
            val,
            grad: 0.0,
            op: Op::Leaf,
            parents: Vec::new(),
        })))
    }

    pub fn data(&self) -> f64 {
        self.0.borrow().val
    }

    pub fn grad(&self) -> f64 {
        self.0.borrow().grad
    }

    pub fn set_data(&self, v: f64) {
        self.0.borrow_mut().val = v;
    }

    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = 0.0;
    }

    fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    pub fn add(&self, other: &Value) -> Value {
        let out = self.data() + other.data();
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Add,
            parents: vec![self.clone(), other.clone()],
        })))
    }

    pub fn sub(&self, other: &Value) -> Value {
        let neg = other.mul(&Value::new(-1.0));
        self.add(&neg)
    }

    pub fn mul(&self, other: &Value) -> Value {
        let out = self.data() * other.data();
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Mul,
            parents: vec![self.clone(), other.clone()],
        })))
    }

    pub fn div(&self, other: &Value) -> Value {
        let out = self.data() / other.data();
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Div,
            parents: vec![self.clone(), other.clone()],
        })))
    }

    pub fn pow(&self, exp: f64) -> Value {
        let out = self.data().powf(exp);
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Pow(exp),
            parents: vec![self.clone()],
        })))
    }

    pub fn exp(&self) -> Value {
        let out = self.data().exp();
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Exp,
            parents: vec![self.clone()],
        })))
    }

    pub fn tanh(&self) -> Value {
        let out = self.data().tanh();
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Tanh,
            parents: vec![self.clone()],
        })))
    }

    pub fn relu(&self) -> Value {
        let v = self.data();
        let out = if v > 0.0 { v } else { 0.0 };
        Value(Rc::new(RefCell::new(NodeData {
            val: out,
            grad: 0.0,
            op: Op::Relu,
            parents: vec![self.clone()],
        })))
    }

    pub fn backward(&self) {
        let mut topo: Vec<Value> = Vec::new();
        let mut visited: HashSet<usize> = HashSet::new();

        fn build(v: &Value, visited: &mut HashSet<usize>, topo: &mut Vec<Value>) {
            let id = v.id();
            if visited.insert(id) {
                let parents = v.0.borrow().parents.clone();
                for p in parents {
                    build(&p, visited, topo);
                }
                topo.push(v.clone());
            }
        }

        build(self, &mut visited, &mut topo);
        self.0.borrow_mut().grad = 1.0;

        for node in topo.into_iter().rev() {
            let (out_val, out_grad, op, parents) = {
                let n = node.0.borrow();
                (n.val, n.grad, n.op, n.parents.clone())
            };
            match op {
                Op::Leaf => {}
                Op::Add => {
                    parents[0].0.borrow_mut().grad += out_grad;
                    parents[1].0.borrow_mut().grad += out_grad;
                }
                Op::Mul => {
                    let a = parents[0].data();
                    let b = parents[1].data();
                    parents[0].0.borrow_mut().grad += b * out_grad;
                    parents[1].0.borrow_mut().grad += a * out_grad;
                }
                Op::Div => {
                    let a = parents[0].data();
                    let b = parents[1].data();
                    parents[0].0.borrow_mut().grad += (1.0 / b) * out_grad;
                    parents[1].0.borrow_mut().grad += (-a / (b * b)) * out_grad;
                }
                Op::Pow(e) => {
                    let a = parents[0].data();
                    parents[0].0.borrow_mut().grad += e * a.powf(e - 1.0) * out_grad;
                }
                Op::Exp => {
                    parents[0].0.borrow_mut().grad += out_val * out_grad;
                }
                Op::Tanh => {
                    parents[0].0.borrow_mut().grad += (1.0 - out_val * out_val) * out_grad;
                }
                Op::Relu => {
                    let a = parents[0].data();
                    parents[0].0.borrow_mut().grad += if a > 0.0 { out_grad } else { 0.0 };
                }
            }
        }
    }
}

pub fn dot(a: &[Value], b: &[Value]) -> Value {
    let mut acc = Value::new(0.0);
    for (x, y) in a.iter().zip(b.iter()) {
        acc = acc.add(&x.mul(y));
    }
    acc
}

pub fn softmax(logits: &[Value]) -> Vec<Value> {
    let exps: Vec<Value> = logits.iter().map(|v| v.exp()).collect();
    let mut sum = Value::new(0.0);
    for e in &exps {
        sum = sum.add(e);
    }
    exps.iter().map(|e| e.div(&sum)).collect()
}

/// Single-head scaled dot-product self-attention for query q against keys/values.
pub fn scaled_attention(q: &[Value], keys: &[Vec<Value>], values: &[Vec<Value>]) -> (Vec<Value>, Vec<Value>) {
    let scale = Value::new((q.len() as f64).sqrt());
    let logits: Vec<Value> = keys.iter().map(|k| dot(q, k).div(&scale)).collect();
    let weights = softmax(&logits);
    let dim = values[0].len();
    let mut ctx: Vec<Value> = Vec::with_capacity(dim);
    for d in 0..dim {
        let mut acc = Value::new(0.0);
        for (w, v) in weights.iter().zip(values.iter()) {
            acc = acc.add(&w.mul(&v[d]));
        }
        ctx.push(acc);
    }
    (weights, ctx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expression_gradients() {
        let x = Value::new(2.0);
        let y = Value::new(-3.0);
        let z = x.mul(&y).add(&x.pow(2.0)).tanh();
        z.backward();
        // z = tanh(-6 + 4) = tanh(-2)
        let expected_z = (-2.0_f64).tanh();
        let dz_dt = 1.0 - expected_z * expected_z;
        assert!((z.data() - expected_z).abs() < 1e-10);
        assert!((x.grad() - dz_dt * (-3.0 + 4.0)).abs() < 1e-10);
        assert!((y.grad() - dz_dt * 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_self_attention_weights_sum_to_one_and_backprop() {
        let q = vec![Value::new(1.0), Value::new(0.5)];
        let keys = vec![
            vec![Value::new(1.0), Value::new(0.2)],
            vec![Value::new(-0.3), Value::new(0.8)],
        ];
        let vals = vec![
            vec![Value::new(2.0), Value::new(1.0)],
            vec![Value::new(0.5), Value::new(4.0)],
        ];
        let (w, ctx) = scaled_attention(&q, &keys, &vals);
        let w_sum: f64 = w.iter().map(|v| v.data()).sum();
        assert!((w_sum - 1.0).abs() < 1e-9);
        let loss = ctx[0].add(&ctx[1]);
        loss.backward();
        assert!(q[0].grad().abs() > 1e-6);
    }
}
