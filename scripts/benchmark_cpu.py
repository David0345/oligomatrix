"""Time the native exact and approximate CPU calculators on the Apple benchmark panels.

Run python3 scripts/benchmark_cpu.py from the checkout. To reuse an existing build,
pass --binary target/release/examples/benchmark_cpu.

Each timed pass starts with fresh calculators and includes the first cold panel.
The control clears the approximate cache before every panel, including reset time.
The separate warm timings average 100 repeats of the first panel per pass.
"""

import argparse
from pathlib import Path
import subprocess

import numpy as np

from benchmark_apple import VIENNA_SHA256, digest, inputs

ROOT = Path(__file__).resolve().parents[1]


def workload(count, changed):
    """Replace a rotating block of positions with entries from the next panel."""
    panels = inputs()[:count]
    if len({s for panel in panels for s in panel}) != 20 * len(panels):
        raise ValueError("Unexpected duplicate in the source benchmark panels")
    if changed == 20:
        return panels
    result = [panels[0]]
    for step, source in enumerate(panels[1:]):
        panel = result[-1].copy()
        for j in range(changed):
            position = (step * changed + j) % 20
            panel[position] = source[position]
        result.append(panel)
    return result


def benchmark(command, panels, temperature, threads, repeats, changed=20):
    raw = "".join(" ".join(panel) + "\n" for panel in panels).encode("ascii")
    reference = None
    for count in threads:
        args = [*command, str(temperature), str(count), str(repeats)]
        data = subprocess.check_output(args, input=raw, cwd=ROOT)
        # Native output contains five f64 times per run, then both f32 arrays.
        if len(data) != 5 * repeats * 8 + 2 * len(panels) * 20 * 20 * 4:
            raise ValueError("Unexpected output size. Rebuild the native benchmark helper.")
        times = np.frombuffer(data, dtype="<f8", count=5 * repeats).reshape(repeats, 5)
        matrices = np.frombuffer(data, dtype="<f4", offset=times.nbytes)
        matrices = matrices.reshape(2, len(panels), 20, 20)
        if not np.isfinite(matrices).all() or not np.isfinite(times).all() or not (times > 0).all():
            raise ValueError("Invalid benchmark output")
        if reference is None:
            reference = matrices
        else:
            np.testing.assert_array_equal(matrices, reference)
        exact, approx, reset, warm_exact, warm_approx = np.median(times, axis=0)
        print(f"{temperature:3} C  threads={count:2}  exact {exact:.3f} ms  "
              f"approximate {approx:.3f} ms  exact / approximate {exact / approx:.2f}x\n"
              f"  approximate with reset {reset:.3f} ms  cache speedup {reset / approx:.2f}x\n"
              f"  warm exact {warm_exact:.4f} ms  warm approximate {warm_approx:.4f} ms", flush=True)

    if temperature == 65 and len(panels) == 1000 and changed == 20:
        if digest(reference[0]) != VIENNA_SHA256:
            raise AssertionError("Exact CPU output differs from the recorded ViennaRNA reference")
        print("  All 400,000 exact energies matched the ViennaRNA reference bit for bit.")
    errors = np.abs(reference[0].astype(np.float64) - reference[1])
    print(f"  MAE {errors.mean():.4f}, P99 {np.percentile(errors, 99):.3f}, "
          f"max {errors.max():.3f} kcal/mol, within 1e-5: {np.mean(errors <= 1e-5):.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="use a prebuilt native example instead of Cargo")
    parser.add_argument("--panels", type=int, default=10, help="first 1 to 1000 benchmark panels")
    parser.add_argument("--changed", type=int, default=20, metavar="N", choices=range(21),
                        help="replace N of 20 entries per step (default 20, first panel cold)")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 8],
                        help="requested worker limits (0 uses up to 8 logical CPUs)")
    parser.add_argument("--temperatures", type=int, nargs="+", choices=[37, 60, 65], default=[37, 60, 65])
    args = parser.parse_args()
    if not 1 <= args.panels <= 1000 or args.repeats < 1 or not all(0 <= n <= 65535 for n in args.threads):
        parser.error("Expected 1–1000 panels, positive repeats and 0–65535 threads")
    command = ["cargo", "run", "--quiet", "--release", "--locked", "--no-default-features",
               "--example", "benchmark_cpu", "--"]
    if args.binary:
        command = [str(args.binary.resolve(strict=True))]
    panels = workload(args.panels, args.changed)
    print(f"{len(panels)} panels of 20 x 20, Mathews 2004, median timing (runs={args.repeats})")
    print(f"Each pass includes the first cold panel, then replaces {args.changed} of 20 entries per step.")
    print("Times per matrix. Cache speedup compares resetting before each panel with reusing the cache.")
    for temperature in args.temperatures:
        benchmark(command, panels, temperature, args.threads, args.repeats, args.changed)


if __name__ == "__main__":
    main()
