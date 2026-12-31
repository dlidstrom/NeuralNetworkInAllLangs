// Licensed under the MIT License.
//
// The network, its trainer and the random numbers all the implementations
// share. The arithmetic follows C/neural.c term by term.

import math;
import std;

// Park-Miller. Unsigned math wraps, so the product is cut to 32 bits as in C.
struct Rand { state: u32 = 1 }

fn next(r: Rand&) -> f64 {
    r.state = r.state * 16807 % 2147483647;
    return r.state / 2147483647.0;
}

// A root struct gives each array storage of its own, so all of them can be
// sized at run time. It has to be a local, and functions take it by reference.
root struct Network {
    n_inputs: i64 = 0,
    n_hidden: i64 = 0,
    n_outputs: i64 = 0,
    weights_hidden: f64[>..] = [],
    biases_hidden: f64[>..] = [],
    weights_output: f64[>..] = [],
    biases_output: f64[>..] = [],
    hidden: f64[>..] = [],
    output: f64[>..] = [],
    grad_hidden: f64[>..] = [],
    grad_output: f64[>..] = [],
}

// Random weights and zero biases.
fn init(n: Network&, n_inputs: i64, n_hidden: i64, n_outputs: i64, rand: Rand&) {
    n.n_inputs = n_inputs;
    n.n_hidden = n_hidden;
    n.n_outputs = n_outputs;
    n.weights_hidden.resize(n_inputs * n_hidden, 0.0);
    n.biases_hidden.resize(n_hidden, 0.0);
    n.weights_output.resize(n_hidden * n_outputs, 0.0);
    n.biases_output.resize(n_outputs, 0.0);
    n.hidden.resize(n_hidden, 0.0);
    n.output.resize(n_outputs, 0.0);
    n.grad_hidden.resize(n_hidden, 0.0);
    n.grad_output.resize(n_outputs, 0.0);
    for i in n_inputs * n_hidden { n.weights_hidden[i] = next(rand) - 0.5; }
    for i in n_hidden * n_outputs { n.weights_output[i] = next(rand) - 0.5; }
}

fn sigmoid(f: f64) -> f64 { return 1.0 / (1.0 + exp(-f)); }
fn sigmoid_prim(f: f64) -> f64 { return f * (1.0 - f); }

// Fills n.output (and n.hidden) for one input.
fn predict(n: Network&, input: f64[:]) {
    for c in n.n_hidden {
        var sum = 0.0;
        for r in n.n_inputs { sum += input[r] * n.weights_hidden[r * n.n_hidden + c]; }
        n.hidden[c] = sigmoid(sum + n.biases_hidden[c]);
    }
    for c in n.n_outputs {
        var sum = 0.0;
        for r in n.n_hidden { sum += n.hidden[r] * n.weights_output[r * n.n_outputs + c]; }
        n.output[c] = sigmoid(sum + n.biases_output[c]);
    }
}

// One step of backpropagation towards the targets y.
fn train(n: Network&, input: f64[:], y: f64[:], lr: f64) {
    predict(n, input);
    for c in n.n_outputs {
        n.grad_output[c] = (n.output[c] - y[c]) * sigmoid_prim(n.output[c]);
    }
    for r in n.n_hidden {
        var sum = 0.0;
        for c in n.n_outputs { sum += n.grad_output[c] * n.weights_output[r * n.n_outputs + c]; }
        n.grad_hidden[r] = sum * sigmoid_prim(n.hidden[r]);
    }
    for r in n.n_hidden {
        for c in n.n_outputs {
            n.weights_output[r * n.n_outputs + c] -= lr * n.grad_output[c] * n.hidden[r];
        }
    }
    for r in n.n_inputs {
        for c in n.n_hidden {
            n.weights_hidden[r * n.n_hidden + c] -= lr * n.grad_hidden[c] * input[r];
        }
    }
    for c in n.n_outputs { n.biases_output[c] -= lr * n.grad_output[c]; }
    for c in n.n_hidden { n.biases_hidden[c] -= lr * n.grad_hidden[c]; }
}

// Appends x with `decimals` digits, padded on the left to `width`, as C's
// "%*.*f" does.
fn format_fixed(out: u8[>..]&, x: f64, width: i64, decimals: i64) {
    var digits: u8[>..] = [];
    format_flt(digits, x, decimals);
    var spaces = width - digits.len;
    while spaces > 0 { out.push(' '); spaces--; }
    out.append(digits);
}
