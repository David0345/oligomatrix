//! Native timing helper for scripts/benchmark_cpu.py. Each input line is one panel.
use oligomatrix::{ApproximateMatrixCalculator, Backend, EnergyMatrix, MatrixCalculator, Model};
use std::io::{self, BufRead, Write};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let temperature = args.next().ok_or("missing temperature")?.parse()?;
    let threads = args.next().ok_or("missing thread limit")?.parse()?;
    let runs: usize = args.next().ok_or("missing repeat count")?.parse()?;
    let panels: Vec<Vec<String>> = io::stdin()
        .lock()
        .lines()
        .map(|line| Ok(line?.split_whitespace().map(str::to_owned).collect()))
        .collect::<io::Result<_>>()?;
    if panels.is_empty() || runs == 0 || panels.iter().any(|panel| panel.len() != 20) {
        return Err("expected positive repeats and 20 strings per panel".into());
    }
    let exact = || MatrixCalculator::new(temperature, Model::Mathews2004, threads);
    let approximate = || {
        ApproximateMatrixCalculator::with_backend(
            temperature,
            Default::default(),
            threads,
            Backend::Cpu,
        )
    };

    // Keep these warm calculators separate from the fresh ones used in each pass.
    let first = &panels[0];
    let mut cached = exact()?;
    let warm_approx = approximate()?;
    cached.matrix(first, first)?;
    warm_approx.matrix(first)?;

    let mut reference: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
    let mut output = io::BufWriter::new(io::stdout().lock());
    for run in 0..runs {
        let mut ms = [0.0; 5];
        // Rotate the exact, approximate and reset-before-each-panel passes.
        for offset in 0..3 {
            let method = (run + offset) % 3;
            let mut values: Vec<EnergyMatrix> = Vec::with_capacity(panels.len());
            let elapsed = if method == 0 {
                let mut calc = exact()?;
                let start = Instant::now();
                for panel in &panels {
                    values.push(calc.matrix(panel, panel)?);
                }
                start.elapsed()
            } else {
                let calc = approximate()?;
                let start = Instant::now();
                for panel in &panels {
                    if method == 2 {
                        calc.clear_cache();
                    }
                    values.push(calc.matrix(panel)?);
                }
                start.elapsed()
            };
            ms[method] = 1000.0 * elapsed.as_secs_f64() / panels.len() as f64;
            let flat: Vec<_> = values
                .into_iter()
                .flat_map(EnergyMatrix::into_values)
                .collect();
            // Both approximate passes must return identical float32 bits.
            let expected = &mut reference[method.min(1)];
            if expected.is_empty() {
                *expected = flat;
            } else if expected
                .iter()
                .map(|v| v.to_bits())
                .ne(flat.iter().map(|v| v.to_bits()))
            {
                return Err("matrix values changed across repetitions or cache modes".into());
            }
        }
        let start = Instant::now();
        for _ in 0..100 {
            std::hint::black_box(cached.matrix(first, first)?);
        }
        ms[3] = 1000.0 * start.elapsed().as_secs_f64() / 100.0;
        let start = Instant::now();
        for _ in 0..100 {
            std::hint::black_box(warm_approx.matrix(first)?);
        }
        ms[4] = 1000.0 * start.elapsed().as_secs_f64() / 100.0;
        // The driver reads five f64 times per run, followed by both f32 arrays.
        for value in ms {
            output.write_all(&value.to_le_bytes())?;
        }
    }
    for value in reference.into_iter().flatten() {
        output.write_all(&value.to_le_bytes())?;
    }
    output.flush()?;
    Ok(())
}
