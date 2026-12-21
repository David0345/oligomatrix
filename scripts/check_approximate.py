"""Verify the CPU or CUDA restricted DP against the research CUDA implementation."""

import argparse
from hashlib import sha256, shake_256

import numpy as np

from oligomatrix import ApproximateEnergyCalculator, EnergyCalculator, approximate_energy_matrix


# SHA-256 of little-endian, row-major float32 output from the original Mathews 2004
# CUDA kernels with a six-base skip limit. Both directions and the diagonal are included.
EXPECTED = {
    37: "1ef9f8e0c2c719c7f1a9e2843cac227656d86704b27a9c1a93b94f72b01158d6",
    60: "0a29f9a39c44e8de3fed56c9ea660b6e0db5b7ab2ae4c1c471a4a713c4cd503f",
    65: "3fd203deef9b010761490dbbc3caea09d32cba23502720a3395a9f7e368ea3f4",
}

# Hashes from the independent research kernels. Keys give temperature, intra and
# inter gap limits, number of side stems per transition, and opposite-arm gap.
CONFIGURED = {
    (37, 6, 6, 1, 2): "7028158c85c64fbba3e68003402bfb325372da83c0624e3045752d6ee3f77272",
    (37, 12, 12, 1, 0): "72f11edcf3724ba789ce09dc466c8bef22818f67e550f469515588e7bf3ae9e4",
    (37, 16, 16, 1, 2): "6466404a277898795be45560da67b93af16adc1f2849b257692ef0ef337d8d19",
    (60, 4, 4, 0, 0): "76cdc0ec89ee8f27822787a36e1eedb9266159ecb3e9a4fb4338a682d83ef4e5",
    (65, 4, 4, 0, 0): "c2cf6e02d7371817b6ae37e3c87f67fa284a7edc1a05cd7b8eb792ad40d91852",
    (60, 6, 2, 0, 0): "cf80af8882671872bbe0b7a3b85b19e204eb9ab401c893c2b9512ea1d1e019d7",
    (65, 2, 6, 0, 0): "425ce356b0a73c9d1e22a52176e02283fc3de9218da8e7ad6f4658c53e9aa11b",
    (60, 6, 6, 1, 0): "c0b8365ebd541271c44c26a2e9f7d0100e5f8834db6136d2f9831349d290ba64",
    (65, 6, 6, 1, 2): "f3c89c11d8f56b607fad67debfe917fdc1da2d3f9d42f3bbdecfb0162c8cd873",
}


def test_panel():
    lengths = (1, 4, 17, 40, 48, 59, 60)
    panel = []
    for i in range(20):
        length = lengths[i % len(lengths)]
        raw = shake_256(f"oligomatrix-cuda-{i}".encode("ascii")).digest(length)
        panel.append("".join("ACGT"[byte % 4] for byte in raw))
    return panel


def check_reference(panel, expected, backend, **options):
    # Compare both APIs independently with the recorded bytes. Exercise the
    # serial and parallel paths on CPU and the default thread limit below.
    calculator = ApproximateEnergyCalculator(backend=backend, threads=1 if backend == "cpu" else 0,
                                             **options)
    result = calculator.matrix(panel)
    one_shot = approximate_energy_matrix(panel, backend=backend, threads=4 if backend == "cpu" else 0,
                                         **options)
    for api, matrix in (("calculator", result), ("one-shot", one_shot)):
        assert matrix.shape == (20, 20) and matrix.dtype == np.float32
        actual = sha256(matrix.astype("<f4", copy=False).tobytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f"{backend} {api} {options}: expected {expected}, got {actual}")
    return calculator, result


def check_cpu_cache(panel, verified):
    calc = ApproximateEnergyCalculator(backend="cpu", temperature=37, threads=4)
    other = ApproximateEnergyCalculator(backend="cpu", temperature=65, threads=1)
    # Mix previously computed pairs with new rows, columns and duplicate inputs.
    initial = calc.matrix(panel[:7])
    np.testing.assert_array_equal(initial, verified[37][:7, :7])
    initial.fill(np.nan)
    indices = [13, 6, 12, 5, 6, 0]
    subset = [panel[i] for i in indices]
    expected = verified[37][np.ix_(indices, indices)]
    result = calc.matrix(subset)
    np.testing.assert_array_equal(result, expected)
    result.fill(np.nan)

    # Interleave two live calculators, then clear and repopulate just one.
    np.testing.assert_array_equal(other.matrix(panel), verified[65])
    cached = calc.matrix(subset)
    np.testing.assert_array_equal(cached, expected)
    calc.clear_cache()
    np.testing.assert_array_equal(calc.matrix(panel), verified[37])
    np.testing.assert_array_equal(cached, expected)
    np.testing.assert_array_equal(other.matrix(subset), verified[65][np.ix_(indices, indices)])


def check_multiple_branches(backend):
    # Two reproducible random pairs for which additional side stems change
    # the optimum. The last column also agrees with the exact reference.
    cases = [(0, 7, 10, [-14.8, -14.9, -14.9, -14.9]),
             (7, 1, 18, [-18.7, -18.7, -19.3, -19.3])]
    reference = EnergyCalculator(temperature=37, model="mathews2004", backend="cpu")
    for seed, i, j, expected in cases:
        panel = []
        for strand in (i, j):
            raw = shake_256(f"branch-check-{seed}-{strand}".encode("ascii")).digest(60)
            panel.append("".join("ACGT"[byte % 4] for byte in raw))
        observed = [
            approximate_energy_matrix(panel, backend=backend, temperature=37, max_branches=count,
                                      intra_gap=16, inter_gap=16, opposite_gap=2)[0, 1]
            for count in (1, 2, 3, 11)
        ]
        np.testing.assert_array_equal(observed, np.asarray(expected, dtype=np.float32))
        assert observed[-1] == reference.matrix(panel[:1], panel[1:])[0, 0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    backend = parser.parse_args().backend
    panel = test_panel()
    for invalid in ("metal", "unknown"):
        with np.testing.assert_raises_regex(ValueError, "requires backend='cpu' or 'cuda'"):
            ApproximateEnergyCalculator(backend=invalid)
        with np.testing.assert_raises_regex(ValueError, "requires backend='cpu' or 'cuda'"):
            approximate_energy_matrix(panel, backend=invalid)
    with np.testing.assert_raises(ValueError):
        ApproximateEnergyCalculator(backend=backend, temperature=64.5)
    verified = {}
    for temperature, expected in EXPECTED.items():
        calculator, result = check_reference(panel, expected, backend, temperature=temperature)
        if backend == "cpu":
            verified[temperature] = result.copy()

        # Reordering and duplicate strands must preserve both orientations of each pair.
        indices = [13, 6, 12, 5, 6, 0]
        subset = [panel[i] for i in indices]
        reference = result[np.ix_(indices, indices)].copy()
        np.testing.assert_array_equal(calculator.matrix(subset), reference)
        np.testing.assert_array_equal(
            approximate_energy_matrix(subset, backend=backend, temperature=temperature), reference)
        np.testing.assert_array_equal(result[np.ix_(indices, indices)], reference)
        assert calculator.matrix([]).shape == (0, 0)
        for invalid in ("", "N", "C" * 61):
            with np.testing.assert_raises(ValueError):
                calculator.matrix([invalid])
        print(f"{backend.upper()} {temperature} C: 400 ordered energies match the research CUDA result bit for bit.")

    if backend == "cpu":
        check_cpu_cache(panel, verified)

    for (temperature, intra, inter, branches, opposite), expected in CONFIGURED.items():
        options = dict(temperature=temperature, intra_gap=intra, inter_gap=inter,
                       max_branches=branches, opposite_gap=opposite)
        _, result = check_reference(panel, expected, backend, **options)
        indices = [5, 6, 0, 5]
        subset = [panel[i] for i in indices]
        np.testing.assert_array_equal(approximate_energy_matrix(subset, backend=backend, **options),
                                      result[np.ix_(indices, indices)])
    print(f"{len(CONFIGURED)} configurable searches match the reference CUDA kernels.")
    check_multiple_branches(backend)

    for options in (dict(max_branches=-1), dict(max_branches=12), dict(intra_gap=31),
                    dict(inter_gap=-1), dict(opposite_gap=1), dict(max_branches=1, opposite_gap=31)):
        with np.testing.assert_raises(ValueError):
            ApproximateEnergyCalculator(backend=backend, **options)


if __name__ == "__main__":
    main()
