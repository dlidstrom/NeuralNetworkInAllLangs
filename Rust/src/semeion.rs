/*
    Licensed under the MIT License.
*/

// Recognizes the Semeion handwritten digits.
// Usage: neural --semeion <file> <hidden neurons> <epochs> <learning rate>

use crate::neural::rnd::Rnd;
use crate::neural::{Trainer, Vector};
use std::process;

const N_INPUTS: usize = 16 * 16;
const N_OUTPUTS: usize = 10;

struct DataItem {
    input: Vector,
    output: Vector,
}

pub fn main(args: &[String]) {
    if args.len() != 4 {
        eprintln!("Usage: neural --semeion <file> <hidden neurons> <epochs> <learning rate>");
        process::exit(1);
    }

    let n_hidden: usize = parse(&args[1], "hidden neurons");
    if n_hidden == 0 {
        eprintln!("There must be at least one hidden neuron");
        process::exit(1);
    }

    let epochs: usize = parse(&args[2], "epochs");
    let lr: f64 = parse(&args[3], "learning rate");
    let mut data = match read_data(&args[0]) {
        Ok(data) => data,
        Err(message) => {
            eprintln!("{message}");
            process::exit(1);
        }
    };

    let mut rnd = Rnd::new();
    let mut trainer = Trainer::new(N_INPUTS, n_hidden, N_OUTPUTS, &mut rnd);
    for _ in 0..epochs {
        shuffle(&mut data, &mut rnd);
        for item in &data {
            trainer.train(&item.input, &item.output, lr);
        }

        // compute accuracy and average confidence
        let mut correct = 0;
        let mut confidence = 0.0;
        for item in &data {
            let (digit, value) = max_output(&trainer.network.predict(&item.input));
            confidence += value;
            if digit == max_output(&item.output).0 {
                correct += 1;
            }
        }

        let count = data.len() as f64;
        println!(
            "accuracy: {:.3} % ({}/{}), avg confidence: {:.3} %",
            correct as f64 / count * 100.0,
            correct,
            data.len(),
            confidence / count * 100.0);
    }

    // predict an item
    let item = &data[10.min(data.len() - 1)];
    for row in item.input.chunks(16) {
        let pixels: String = row.iter().map(|&x| if x >= 0.5 { '*' } else { ' ' }).collect();
        println!("{pixels}");
    }

    let prediction = trainer.network.predict(&item.input);
    let (best, _) = max_output(&prediction);
    println!("Prediction (output from network for the above input):");
    for (digit, value) in prediction.iter().enumerate() {
        let percent = format!("{:.3} %", value * 100.0);
        if digit == best {
            println!("{digit}: {percent:>8} <-- best prediction");
        } else {
            println!("{digit}: {percent:>8}");
        }
    }
}

fn parse<T: std::str::FromStr>(text: &str, name: &str) -> T {
    match text.parse() {
        Ok(value) => value,
        Err(_) => {
            eprintln!("Invalid {name}: {text}");
            process::exit(1);
        }
    }
}

// Each line holds 256 pixels followed by 10 outputs, one for each digit.
fn read_data(path: &str) -> Result<Vec<DataItem>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let mut data = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let numbers: Vec<f64> = line
            .split_whitespace()
            .map(|x| x.parse())
            .collect::<Result<_, _>>()
            .map_err(|e| format!("{path}, line {}: {e}", index + 1))?;
        if numbers.is_empty() {
            continue;
        }

        if numbers.len() != N_INPUTS + N_OUTPUTS {
            return Err(format!(
                "{path}, line {}: expected {} numbers, found {}",
                index + 1,
                N_INPUTS + N_OUTPUTS,
                numbers.len()));
        }

        data.push(DataItem {
            input: numbers[..N_INPUTS].to_vec(),
            output: numbers[N_INPUTS..].to_vec(),
        });
    }

    if data.is_empty() {
        return Err(format!("{path} has no data"));
    }

    Ok(data)
}

// The same shuffle as the other implementations, so they learn the same weights.
fn shuffle(data: &mut Vec<DataItem>, rnd: &mut Rnd) {
    for i in 0..data.len() {
        let j = (rnd.next_float() * data.len() as f64).floor() as usize;
        data.swap(i, j);
    }
}

// The index and value of the largest output, taking the last one on a tie.
fn max_output(output: &Vector) -> (usize, f64) {
    let mut best = 0;
    for i in 1..output.len() {
        if output[i] >= output[best] {
            best = i;
        }
    }

    (best, output[best])
}
