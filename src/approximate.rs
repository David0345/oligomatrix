//! CPU implementation of the restricted recurrence in cuda/approximate_configured.cu.
//! All positions are zero-based. Each strand keeps its actual length, so no
//! padding positions participate in transitions or in the final minimum.

use std::sync::Arc;

use rayon::prelude::*;

use crate::folding::{PAIR, REVERSE};
use crate::matrix::validate_axis;
use crate::params::Params;
use crate::workers::Workers;
use crate::{ApproximateOptions, MatrixError};

const MAX_LEN: usize = 60;
const STEM: usize = 5;
const INF: i32 = 1_000_000;
type Table = [[i32; MAX_LEN]; MAX_LEN];
type Tail = [i32; MAX_LEN + 1];

pub(crate) struct CpuApproximate {
    params: Arc<Params>,
    options: ApproximateOptions,
    workers: Workers,
}

impl CpuApproximate {
    pub(crate) fn new(params: Arc<Params>, options: ApproximateOptions, threads: usize) -> Self {
        Self {
            params,
            options,
            workers: Workers::new(threads),
        }
    }

    pub(crate) fn fold(&self, panel: &[String]) -> Result<Vec<f32>, MatrixError> {
        let n = panel.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if validate_axis(panel)? > MAX_LEN {
            return Err(MatrixError::InvalidInput(
                "Approximate strands must contain 1 to 60 bases",
            ));
        }
        let cells = n
            .checked_mul(n)
            .ok_or_else(|| MatrixError::Allocation("Matrix too large".into()))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(cells)
            .map_err(|error| MatrixError::Allocation(error.to_string()))?;
        let profile = |s: &String| Profile::new(s, &self.params, self.options);
        let pair = |profiles: &[Profile], job: usize| {
            let a = &profiles[job / n];
            let b = &profiles[job % n];
            if self.options.max_branches == 0 {
                pair_energy::<false>(a, b, &self.params, self.options)
            } else {
                pair_energy::<true>(a, b, &self.params, self.options)
            }
        };
        if let Some(pool) = self.workers.pool_for(cells)? {
            pool.install(|| {
                let profiles: Vec<_> = panel.par_iter().map(profile).collect();
                (0..cells)
                    .into_par_iter()
                    .map(|job| pair(&profiles, job))
                    .collect_into_vec(&mut values);
            });
        } else {
            let profiles: Vec<_> = panel.iter().map(profile).collect();
            values.extend((0..cells).map(|job| pair(&profiles, job)));
        }
        Ok(values)
    }
}

#[inline]
fn kind(a: u8, b: u8) -> u8 {
    PAIR[a as usize][b as usize]
}

struct Profile {
    // One sentinel at either end for flanking-base lookups.
    bases: [u8; MAX_LEN + 2],
    len: usize,
    prefix: Tail,
    suffix: Tail,
    windows: Option<Box<Table>>,
}

impl Profile {
    fn new(strand: &str, p: &Params, options: ApproximateOptions) -> Self {
        let n = strand.len();
        let mut bases = [0; MAX_LEN + 2];
        for (byte, dest) in strand.bytes().zip(&mut bases[1..]) {
            *dest = match byte {
                b'A' => 1,
                b'C' => 2,
                b'G' => 3,
                b'T' => 4,
                _ => unreachable!("validated strand"),
            };
        }
        let s = &bases[1..];
        let mut closed = [[INF; MAX_LEN]; MAX_LEN];
        for span in STEM - 1..n {
            for i in 0..n - span {
                let j = i + span;
                let outer = kind(s[i], s[j]);
                if outer == 0 {
                    continue;
                }
                let mut best = p.hairpin(outer, &s[i..=j]);
                for gap in 0..=options.intra_gap {
                    if gap + STEM + 1 > span {
                        break;
                    }
                    for left in 0..=gap {
                        let right = gap - left;
                        let k = i + 1 + left;
                        let l = j - 1 - right;
                        let child = closed[k][l];
                        if child < INF {
                            let edge = p.internal(
                                left,
                                right,
                                outer,
                                kind(s[l], s[k]),
                                s[i + 1],
                                s[j - 1],
                                s[k - 1],
                                s[l + 1],
                            );
                            best = best.min(child + edge);
                        }
                    }
                }
                closed[i][j] = best;
            }
        }

        // Branches are evaluated before adding exterior energies to the stems.
        let windows = (options.max_branches > 0)
            .then(|| branch_windows(&closed, &bases, n, p, options.max_branches));
        for i in 0..n {
            for j in i + STEM - 1..n {
                if closed[i][j] < INF {
                    closed[i][j] += p.exterior(kind(s[i], s[j]), bases[i], s[j + 1]);
                }
            }
        }

        // At most two disjoint structures on each free end. Read from the
        // previous pass and accumulate each new prefix/suffix independently.
        let mut prefix: Tail = [0; MAX_LEN + 1];
        let mut suffix: Tail = [0; MAX_LEN + 1];
        for _ in 0..2 {
            let old_prefix = prefix;
            let old_suffix = suffix;
            for end in STEM..=n {
                let mut best = prefix[end - 1];
                for start in 0..=end - STEM {
                    best = best.min(old_prefix[start] + closed[start][end - 1]);
                }
                prefix[end] = best;
            }
            for start in (0..n).rev() {
                let mut best = suffix[start + 1];
                for end in start + STEM..=n {
                    best = best.min(closed[start][end - 1] + old_suffix[end]);
                }
                suffix[start] = best;
            }
        }
        Self {
            bases,
            len: n,
            prefix,
            suffix,
            windows,
        }
    }
}

// Minimum cost of one or more disjoint stems on each inclusive interval.
fn branch_windows(closed: &Table, bases: &[u8], n: usize, p: &Params, limit: usize) -> Box<Table> {
    let mut windows = Box::new([[INF; MAX_LEN]; MAX_LEN]);
    let stem_cost = |i: usize, j: usize| {
        let pair = kind(bases[i + 1], bases[j + 1]);
        closed[i][j] + p.multibranch(pair, bases[i], bases[j + 2])
    };
    for span in STEM - 1..n {
        for i in 0..n - span {
            let j = i + span;
            let mut best = INF;
            if closed[i][j] < INF {
                best = stem_cost(i, j);
            }
            if span >= STEM {
                let previous = windows[i + 1][j].min(windows[i][j - 1]);
                if previous < INF {
                    best = best.min(previous + p.ml_base);
                }
            }
            windows[i][j] = best;
        }
    }

    // Visit right endpoints in reverse so a prefix still belongs to the
    // preceding depth. Then account for uncovered positions after the stem.
    for (i, row) in windows.iter_mut().enumerate().take(n) {
        for count in 2..=limit.min((n - i) / STEM) {
            let first_end = i + count * STEM - 1;
            for j in (first_end..n).rev() {
                let mut best = row[j];
                for k in i + (count - 1) * STEM..=j + 1 - STEM {
                    if row[k - 1] < INF && closed[k][j] < INF {
                        best = best.min(row[k - 1] + stem_cost(k, j));
                    }
                }
                row[j] = best;
            }
            for j in first_end + 1..n {
                if row[j - 1] < INF {
                    row[j] = row[j].min(row[j - 1] + p.ml_base);
                }
            }
        }
    }
    windows
}

fn multiloop(
    a: &Profile,
    b: &Profile,
    i: usize,
    j: usize,
    inner: &Table,
    opposite_gap: usize,
    ml_base: i32,
) -> i32 {
    let wa = a.windows.as_ref().unwrap();
    let wb = b.windows.as_ref().unwrap();
    let mut best = INF;
    for skip in 0..=opposite_gap {
        let penalty = skip as i32 * ml_base;
        if j > skip {
            let l = j - 1 - skip;
            for k in i + 1 + STEM..a.len {
                let forest = wa[i + 1][k - 1];
                if forest < INF && inner[k][l] < INF {
                    best = best.min(forest + inner[k][l] + penalty);
                }
            }
        }
        let k = i + 1 + skip;
        if k < a.len {
            for h in 0..j.saturating_sub(STEM) {
                let forest = wb[h + 1][j - 1];
                if forest < INF && inner[k][h] < INF {
                    best = best.min(forest + inner[k][h] + penalty);
                }
            }
        }
    }
    best
}

// Rows are visited in descending order. With branches disabled a transition
// reads at most inter_gap + 1 subsequent rows. The last slot is the current row.
fn pair_energy<const BRANCHES: bool>(
    a: &Profile,
    b: &Profile,
    p: &Params,
    options: ApproximateOptions,
) -> f32 {
    const SLOTS: usize = 32;
    let left = &a.bases;
    let right = &b.bases;
    let mut ring = [[INF; MAX_LEN]; SLOTS];
    let mut inner = [[INF; MAX_LEN]; MAX_LEN];
    let mut minimum = INF;
    for i in (0..a.len).rev() {
        for j in 0..b.len {
            let outer = kind(left[i + 1], right[j + 1]);
            if outer == 0 {
                ring[i % SLOTS][j] = INF;
                continue;
            }
            let rev = REVERSE[outer as usize];
            let mut current = a.suffix[i + 1]
                + b.prefix[j]
                + p.duplex_init
                + p.exterior(rev, right[j], left[i + 2]);
            for da in 0..(options.inter_gap + 1).min(a.len - i - 1) {
                let k = i + 1 + da;
                let row = &ring[k % SLOTS];
                for db in 0..j.min(options.inter_gap - da + 1) {
                    let l = j - 1 - db;
                    let child = row[l];
                    if child < INF {
                        let edge = p.internal(
                            da,
                            db,
                            outer,
                            kind(right[l + 1], left[k + 1]),
                            left[i + 2],
                            right[j],
                            left[k],
                            right[l + 2],
                        );
                        current = current.min(child + edge);
                    }
                }
            }
            if BRANCHES {
                let split = multiloop(a, b, i, j, &inner, options.opposite_gap, p.ml_base);
                if split < INF {
                    let close = p.ml_closing + p.multibranch(rev, right[j], left[i + 2]);
                    current = current.min(split + close);
                }
                inner[i][j] = current + p.multibranch(outer, left[i], right[j + 2]);
            }
            ring[i % SLOTS][j] = current;
            let ends = a.prefix[i] + b.suffix[j + 1] + p.exterior(outer, left[i], right[j + 2]);
            minimum = minimum.min(current + ends);
        }
    }
    // Preserve the CUDA order of float32 operations for bitwise comparison.
    let separate = a.suffix[0] as f32 / 100.0 + b.suffix[0] as f32 / 100.0;
    (minimum as f32 / 100.0).min(separate)
}

#[cfg(test)]
mod tests {
    use crate::{ApproximateMatrixCalculator, ApproximateOptions, Backend, MatrixError};

    fn cpu(options: ApproximateOptions, threads: usize) -> ApproximateMatrixCalculator {
        ApproximateMatrixCalculator::with_backend(37.0, options, threads, Backend::Cpu).unwrap()
    }

    #[test]
    fn checks_inputs_without_a_gpu() {
        let options = ApproximateOptions::default();
        let calc = cpu(options, 0);
        assert_eq!(calc.matrix(&[]).unwrap().shape(), (0, 0));
        assert_eq!(calc.matrix(&["A".into()]).unwrap().as_slice(), &[0.0]);
        for invalid in [String::new(), "N".into(), "C".repeat(61)] {
            assert!(matches!(
                calc.matrix(&[invalid]),
                Err(MatrixError::InvalidInput(_))
            ));
        }
        assert!(matches!(
            ApproximateMatrixCalculator::with_backend(37.0, options, 1, Backend::Metal),
            Err(MatrixError::InvalidInput(_))
        ));
    }

    #[test]
    fn serial_and_parallel_preserve_order_and_duplicates() {
        let panel = ["GAT".into(), "ATCG".into(), "A".into(), "GAT".into()];
        for gap in [0, 4, 6, 30] {
            let options = ApproximateOptions {
                intra_gap: gap,
                inter_gap: gap,
                ..Default::default()
            };
            let serial = cpu(options, 1).matrix(&panel).unwrap();
            let parallel = cpu(options, 4).matrix(&panel).unwrap();
            assert_eq!(serial.shape(), (4, 4));
            assert_eq!(serial.as_slice(), parallel.as_slice());
            assert_eq!(&serial.as_slice()[..4], &serial.as_slice()[12..]);
            for row in serial.as_slice().chunks_exact(4) {
                assert_eq!(row[0], row[3]);
            }
        }
    }

    #[test]
    fn agrees_with_recorded_branch_fixture() {
        // Second deterministic case from scripts/check_approximate.py.
        let panel = [
            "AGTTTTAGCGTAAGCTTGCGGAAGCAGTCAAAGGGCCCTGCCTTTGGTCCGACACTTCCC".into(),
            "TGGGAATTTCGAGAAAAACAGTTGGGAAATGTATAATGTTCCACCATTCCCTACTTCCGA".into(),
        ];
        for (max_branches, expected) in [(1, -18.7), (2, -18.7), (3, -19.3), (11, -19.3)] {
            let options = ApproximateOptions {
                intra_gap: 16,
                inter_gap: 16,
                max_branches,
                opposite_gap: 2,
            };
            let matrix = cpu(options, 2).matrix(&panel).unwrap();
            assert_eq!(matrix.as_slice()[1], expected);
        }
    }
}
