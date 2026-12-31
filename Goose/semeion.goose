// Licensed under the MIT License.
//
// Recognizes the Semeion handwritten digits.
// Usage: main --semeion <file> <hidden neurons> <epochs> <learning rate>

import os;
import std;
import math;
import neural;

let N_INPUTS = 256;
let N_OUTPUTS = 10;
let ITEM_SIZE = 266;                    // 256 pixels, then 10 outputs
let MAX_HIDDEN = 1000;

fn fail(message: u8[:]) -> i64 {
    var line: u8[>..] = [];
    line.append(message);
    line.push('\n');
    write_stderr(line);
    return 1;
}

// All of text as a count, or false.
fn parse_count(text: u8[:]) -> i64, bool {
    guard text.len > 0 && ascii::is_digit(text[0]) else { return 0, false; }
    let value, ok = parse_int(text);
    return value, ok;
}

// Appends one item per line to items, skipping empty lines. Returns 0, or
// 1 after saying what is wrong.
fn read_items(path: u8[:], items: f64[>..]&) -> i64 {
    var text: u8[>..] = [];
    guard read_file(path, text) else { return fail(str("Cannot read ", path)); }
    for line, index in split(text, '\n') {
        let numbers = words(line);
        if numbers.len == 0 { continue; }
        if numbers.len != ITEM_SIZE {
            return fail(str(path, ", line ", index + 1, ": expected ", ITEM_SIZE,
                            " numbers, found ", numbers.len));
        }
        for word in numbers {
            let value, ok = parse_flt(word);
            guard ok else { return fail(str(path, ", line ", index + 1, ": not a number")); }
            items.push(value);
        }
    }
    if items.len == 0 { return fail(str(path, " has no data")); }
    return 0;
}

// The same shuffle as the other implementations, so they learn the same
// weights.
fn shuffle(order: i64[>..]&, rand: Rand&) {
    let count = order.len;
    for i in count {
        let j = floor(next(rand) * count) as i64;
        let swap = order[i];
        order[i] = order[j];
        order[j] = swap;
    }
}

// The index of the largest output, taking the last one on a tie.
fn max_output(output: f64[:]) -> i64 {
    var best = 0;
    for i in 1..N_OUTPUTS {
        if output[i] >= output[best] { best = i; }
    }
    return best;
}

fn semeion_main(a: u8[:][:]) -> i64 {
    guard a.len == 4 else {
        return fail("Usage: main --semeion <file> <hidden neurons> <epochs> <learning rate>");
    }
    let n_hidden, hidden_ok = parse_count(a[1]);
    guard hidden_ok else { return fail(str("Invalid hidden neurons: ", a[1])); }
    guard n_hidden >= 1 && n_hidden <= MAX_HIDDEN else {
        return fail(str("Hidden neurons must be 1 to ", MAX_HIDDEN));
    }
    let epochs, epochs_ok = parse_count(a[2]);
    guard epochs_ok else { return fail(str("Invalid epochs: ", a[2])); }
    let lr, lr_ok = parse_flt(a[3]);
    guard lr_ok else { return fail(str("Invalid learning rate: ", a[3])); }

    var items: f64[>..] = [];
    let status = read_items(a[0], items);
    guard status == 0 else { return status; }
    let count = items.len / ITEM_SIZE;
    var order: i64[>..] = [];
    for i in count { order.push(i); }

    var rand = Rand { .. };
    var n = Network { .. };
    init(n, N_INPUTS, n_hidden, N_OUTPUTS, rand);
    for epoch in epochs {
        shuffle(order, rand);
        for i in count {
            let start = order[i] * ITEM_SIZE;
            train(n, items[start..start + N_INPUTS], items[start + N_INPUTS..start + ITEM_SIZE], lr);
        }

        // accuracy and average confidence
        var correct = 0;
        var confidence = 0.0;
        for i in count {
            let start = order[i] * ITEM_SIZE;
            predict(n, items[start..start + N_INPUTS]);
            let digit = max_output(n.output);
            confidence += n.output[digit];
            if digit == max_output(items[start + N_INPUTS..start + ITEM_SIZE]) { correct++; }
        }
        var line: u8[>..] = [];
        line.append("accuracy: ");
        format_fixed(line, (correct as f64) / count * 100.0, 0, 3);
        format(line, " % (", correct, "/", count, "), avg confidence: ");
        format_fixed(line, confidence / count * 100.0, 0, 3);
        line.append(" %\n");
        write_stdout(line);
    }

    // predict an item
    let shown = if count > 10 { 10 } else { count - 1 };
    let start = order[shown] * ITEM_SIZE;
    let input = items[start..start + N_INPUTS];
    var s: u8[>..] = [];
    for x, i in input {
        s.push(if x >= 0.5 { '*' } else { ' ' });
        if i % 16 == 15 { s.push('\n'); }
    }
    predict(n, input);
    let best = max_output(n.output);
    s.append("Prediction (output from network for the above input):\n");
    for v, i in n.output {
        format(s, i, ": ");
        format_fixed(s, v * 100.0, 6, 3);
        s.append(" %");
        if i == best { s.append(" <-- best prediction"); }
        s.push('\n');
    }
    write_stdout(s);
    return 0;
}
