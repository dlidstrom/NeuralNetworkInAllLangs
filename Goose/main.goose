// Licensed under the MIT License.
//
// Teaches a network XOR, XNOR, OR, AND, NOR and NAND, or with --semeion
// learns the Semeion handwritten digits (semeion.goose).

import os;
import std;
import neural;
import semeion;

// Each value like " %9.6f", then a newline.
fn push_row(out: u8[>..]&, values: f64[:]) {
    for v in values {
        out.push(' ');
        format_fixed(out, v, 9, 6);
    }
    out.push('\n');
}

fn main() {
    let a = args();
    if a.len > 1 && compare(a[1], "--semeion") == 0 {
        exit(semeion_main(a[2..]));
    }

    let iters = 4000;
    let inputs: f64[8] = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
    // XOR XNOR OR AND NOR NAND
    let outputs: f64[24] = [
        0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
        1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        1.0, 0.0, 1.0, 0.0, 0.0, 1.0,
        0.0, 1.0, 1.0, 1.0, 0.0, 0.0,
    ];
    var rand = Rand { .. };
    var n = Network { .. };
    init(n, 2, 2, 6, rand);
    for i in iters {
        let k = i % 4;
        train(n, inputs[k * 2..k * 2 + 2], outputs[k * 6..k * 6 + 6], 1.0);
    }

    var s: u8[>..] = [];
    format(s, "Result after ", iters, " iterations\n");
    s.append("        XOR  XNOR    OR   AND   NOR  NAND\n");
    for k in 4 {
        let input = inputs[k * 2..k * 2 + 2];
        predict(n, input);
        format_fixed(s, input[0], 0, 0);
        s.push(',');
        format_fixed(s, input[1], 0, 0);
        s.append(" =");
        for v in n.output {
            s.push(' ');
            format_fixed(s, v, 0, 3);
        }
        s.push('\n');
    }
    s.append("weights hidden:\n");
    push_row(s, n.weights_hidden[0..2]);
    push_row(s, n.weights_hidden[2..4]);
    s.append("biases hidden:\n");
    push_row(s, n.biases_hidden);
    s.append("weights output:\n");
    push_row(s, n.weights_output[0..6]);
    push_row(s, n.weights_output[6..12]);
    s.append("biases output:\n");
    push_row(s, n.biases_output);
    write_stdout(s);
}
