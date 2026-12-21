use std::collections::{HashMap, HashSet, VecDeque};
use std::str::FromStr;
use std::sync::Arc;

use rayon::prelude::*;

use crate::approximate::CpuApproximate;
use crate::cuda::ApproximateFold;
use crate::gpu::{GpuFold, MAX_BASES};
use crate::params::Params;
use crate::workers::Workers;
use crate::{MatrixError, Model, folding};

const BATCH_SIZE: usize = 512;
const MAX_PAIR_LENGTH: usize = 32_700;
type Pair = (usize, usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Backend {
    Cpu,
    Cuda,
    Metal,
}

impl FromStr for Backend {
    type Err = MatrixError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "cpu" => Ok(Self::Cpu),
            "cuda" => Ok(Self::Cuda),
            "metal" => Ok(Self::Metal),
            _ => Err(MatrixError::InvalidInput(
                "Expected backend='cpu', 'cuda' or 'metal'",
            )),
        }
    }
}

/// An owned, row-major matrix in kcal/mol.
pub struct EnergyMatrix {
    shape: (usize, usize),
    values: Vec<f32>,
}

impl EnergyMatrix {
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    pub fn as_slice(&self) -> &[f32] {
        &self.values
    }

    pub fn into_values(self) -> Vec<f32> {
        self.values
    }
}

/// Search limits for the approximate DNA dimer recurrence.
///
/// The default uses gap limits of six and disables side branches.
/// All configurations allow up to two disjoint, unbranched structures per free end.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ApproximateOptions {
    /// Maximum total unpaired bases between successive pairs of a single-strand
    /// stem, summed across the two sides of an internal loop (0–30).
    pub intra_gap: usize,
    /// Maximum total unpaired bases in an ordinary internal loop between two
    /// successive interstrand contacts, summed across the strands (0–30).
    pub inter_gap: usize,
    /// Maximum number of disjoint intrachain side stems on one strand between
    /// two successive interstrand contacts (0–11). The limit applies independently
    /// at each transition. A value of zero disables these multiloop transitions.
    pub max_branches: usize,
    /// Maximum unpaired bases on the other strand in a multiloop transition
    /// with side stems (0–30). Must be zero when side stems are disabled.
    pub opposite_gap: usize,
}

impl Default for ApproximateOptions {
    fn default() -> Self {
        Self {
            intra_gap: 6,
            inter_gap: 6,
            max_branches: 0,
            opposite_gap: 0,
        }
    }
}

impl ApproximateOptions {
    fn validate(&self) -> Result<(), MatrixError> {
        if self.intra_gap > 30 || self.inter_gap > 30 || self.opposite_gap > 30 {
            return Err(MatrixError::InvalidInput(
                "intra_gap, inter_gap and opposite_gap must each be between 0 and 30",
            ));
        }
        if self.max_branches > 11 {
            return Err(MatrixError::InvalidInput(
                "max_branches must be between 0 and 11",
            ));
        }
        if self.max_branches == 0 && self.opposite_gap != 0 {
            return Err(MatrixError::InvalidInput(
                "opposite_gap must be zero when max_branches is zero",
            ));
        }
        Ok(())
    }
}

enum ApproximateBackend {
    Cpu(CpuApproximate),
    Cuda(ApproximateFold),
}

/// Computes approximate, ordered DNA MFE matrices using the Mathews 2004 model.
pub struct ApproximateMatrixCalculator {
    backend: ApproximateBackend,
}

impl ApproximateMatrixCalculator {
    pub(crate) const INVALID_BACKEND: MatrixError =
        MatrixError::InvalidInput("Approximate folding requires backend='cpu' or 'cuda'");

    /// Create a CUDA calculator at one of the reference temperatures (37, 60 or 65 °C).
    /// The recurrence uses min_loop_size=0 and allows up to six unpaired bases
    /// between successive inter-strand contacts, summed across both strands.
    pub fn new(temperature: f64) -> Result<Self, MatrixError> {
        Self::with_options(temperature, ApproximateOptions::default())
    }

    /// Create a CUDA calculator using the supplied limits at 37, 60 or 65 °C.
    pub fn with_options(
        temperature: f64,
        options: ApproximateOptions,
    ) -> Result<Self, MatrixError> {
        Self::with_backend(temperature, options, 0, Backend::Cuda)
    }

    /// Select CPU or CUDA. On CPU, zero threads means up to eight logical CPUs.
    pub fn with_backend(
        temperature: f64,
        options: ApproximateOptions,
        threads: usize,
        backend: Backend,
    ) -> Result<Self, MatrixError> {
        if ![37.0, 60.0, 65.0].contains(&temperature) {
            return Err(MatrixError::InvalidInput(
                "Approximate folding supports temperatures of 37, 60 or 65 degrees Celsius",
            ));
        }
        options.validate()?;
        let params = Params::shared(Model::Mathews2004, temperature)?;
        let backend = match backend {
            Backend::Cpu => ApproximateBackend::Cpu(CpuApproximate::new(params, options, threads)),
            Backend::Cuda => ApproximateBackend::Cuda(ApproximateFold::new(&params, options)?),
            Backend::Metal => return Err(Self::INVALID_BACKEND),
        };
        Ok(Self { backend })
    }

    /// Drop cached CPU profiles and ordered pairs. In-flight calls keep their
    /// previous data. The CUDA backend does not cache pairs.
    pub fn clear_cache(&self) {
        if let ApproximateBackend::Cpu(cpu) = &self.backend {
            cpu.clear_cache();
        }
    }

    /// Fold all ordered pairs in the supplied panel, including homodimers.
    /// Each strand must contain 1–60 uppercase A/C/G/T bases. A panel of N strands
    /// yields an N × N row-major matrix of energies in kcal/mol, in input order.
    /// CPU calculators cache up to 512 distinct strands and their ordered pairs.
    /// A panel that would exceed this limit starts a new cache. Panels with
    /// more than 512 entries bypass the cache without changing it.
    pub fn matrix(&self, panel: &[String]) -> Result<EnergyMatrix, MatrixError> {
        let values = match &self.backend {
            ApproximateBackend::Cpu(cpu) => cpu.fold(panel)?,
            ApproximateBackend::Cuda(gpu) => gpu.fold(panel)?,
        };
        Ok(EnergyMatrix {
            shape: (panel.len(), panel.len()),
            values,
        })
    }
}

struct Axis<'a> {
    ids: Vec<usize>,
    unique: Vec<(usize, &'a [u8])>,
}

impl<'a> Axis<'a> {
    fn index(sequences: &'a [String], known: &mut HashMap<String, usize>) -> Self {
        let mut ids = Vec::with_capacity(sequences.len());
        let mut unique = Vec::new();
        let mut seen = HashSet::new();
        for seq in sequences {
            let id = match known.get(seq) {
                Some(&id) => id,
                None => {
                    let id = known.len();
                    known.insert(seq.clone(), id);
                    id
                }
            };
            ids.push(id);
            if seen.insert(id) {
                unique.push((id, seq.as_bytes()));
            }
        }
        Self { ids, unique }
    }
}

struct MatrixAxes<'a> {
    rows: Axis<'a>,
    columns: Axis<'a>,
    cells: usize,
}

impl<'a> MatrixAxes<'a> {
    fn diagonal_is_strict_minimum(&self, cache: &HashMap<Pair, f32>) -> bool {
        let rows = &self.rows.ids;
        let columns = &self.columns.ids;
        for (i, (&row, &column)) in rows.iter().zip(columns).enumerate() {
            let diagonal = cache[&(row, column)];
            for (j, (&other_row, &other_column)) in rows.iter().zip(columns).enumerate() {
                if i != j
                    && (cache[&(row, other_column)] <= diagonal
                        || cache[&(other_row, column)] <= diagonal)
                {
                    return false;
                }
            }
        }
        !rows.is_empty()
    }

    fn pairs(&self) -> impl Iterator<Item = (Pair, &'a [u8], &'a [u8])> + '_ {
        self.rows.unique.iter().flat_map(|&(i, row)| {
            self.columns
                .unique
                .iter()
                .map(move |&(j, col)| ((i, j), row, col))
        })
    }

    fn assemble(&self, cache: &HashMap<Pair, f32>) -> Result<EnergyMatrix, MatrixError> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(self.cells)
            .map_err(|error| MatrixError::Allocation(error.to_string()))?;
        for &i in &self.rows.ids {
            values.extend(self.columns.ids.iter().map(|&j| cache[&(i, j)]));
        }
        Ok(EnergyMatrix {
            shape: (self.rows.ids.len(), self.columns.ids.len()),
            values,
        })
    }
}

pub(crate) struct Job<'a> {
    pair: Pair,
    pub(crate) row: &'a [u8],
    pub(crate) column: &'a [u8],
    pub(crate) column_energy: f32,
}

/// Caches ordered pairs for one temperature and one parameter model.
pub struct MatrixCalculator {
    params: Arc<Params>,
    workers: Workers,
    gpu: Option<GpuFold>,
    ids: HashMap<String, usize>,
    monomers: HashMap<usize, f32>,
    pairs: HashMap<Pair, f32>,
}

impl MatrixCalculator {
    /// A thread limit of zero selects up to eight available logical CPUs.
    pub fn new(temperature: f64, model: Model, threads: usize) -> Result<Self, MatrixError> {
        Self::with_backend(temperature, model, threads, Backend::Cpu)
    }

    pub fn with_backend(
        temperature: f64,
        model: Model,
        threads: usize,
        backend: Backend,
    ) -> Result<Self, MatrixError> {
        let params = Params::shared(model, temperature)?;
        let gpu = GpuFold::new(backend, &params)?;
        Ok(Self {
            params,
            gpu,
            workers: Workers::new(threads),
            ids: HashMap::new(),
            monomers: HashMap::new(),
            pairs: HashMap::new(),
        })
    }

    pub fn matrix(
        &mut self,
        rows: &[String],
        columns: &[String],
    ) -> Result<EnergyMatrix, MatrixError> {
        let axes = self.index_matrix(rows, columns)?;
        self.compute_missing(std::slice::from_ref(&axes))?;
        axes.assemble(&self.pairs)
    }

    /// Fold each row group against its corresponding column group in input order.
    pub fn matrices(
        &mut self,
        rows: &[Vec<String>],
        columns: &[Vec<String>],
        diagonal_min_only: bool,
    ) -> Result<Vec<EnergyMatrix>, MatrixError> {
        if rows.len() != columns.len() {
            return Err(MatrixError::InvalidInput(
                "Both inputs must contain the same number of groups",
            ));
        }
        if diagonal_min_only && rows.iter().zip(columns).any(|(r, c)| r.len() != c.len()) {
            return Err(MatrixError::InvalidInput(
                "diagonal_min_only requires square matrices",
            ));
        }
        let axes = rows
            .iter()
            .zip(columns)
            .map(|(r, c)| self.index_matrix(r, c))
            .collect::<Result<Vec<_>, _>>()?;
        self.compute_missing(&axes)?;
        axes.iter()
            .filter(|matrix| !diagonal_min_only || matrix.diagonal_is_strict_minimum(&self.pairs))
            .map(|matrix| matrix.assemble(&self.pairs))
            .collect()
    }

    fn index_matrix<'a>(
        &mut self,
        rows: &'a [String],
        columns: &'a [String],
    ) -> Result<MatrixAxes<'a>, MatrixError> {
        let longest_row = validate_axis(rows)?;
        let longest_column = validate_axis(columns)?;
        let cells = rows
            .len()
            .checked_mul(columns.len())
            .ok_or_else(|| MatrixError::Allocation("Matrix too large".into()))?;
        if cells != 0 && longest_row + longest_column > MAX_PAIR_LENGTH {
            return Err(MatrixError::InvalidInput(
                "Combined fragment length exceeds 32700",
            ));
        }
        if cells != 0 && self.gpu.is_some() && longest_row + longest_column > MAX_BASES {
            return Err(MatrixError::InvalidInput(
                "GPU backends support a combined fragment length up to 128; use backend='cpu' for longer pairs",
            ));
        }
        Ok(MatrixAxes {
            rows: Axis::index(rows, &mut self.ids),
            columns: Axis::index(columns, &mut self.ids),
            cells,
        })
    }

    fn compute_missing(&mut self, matrices: &[MatrixAxes<'_>]) -> Result<(), MatrixError> {
        // Round-robin across matrices so a worker batch can contain unrelated
        // matrices even when each matrix is larger than a single GPU dispatch.
        let mut pending: VecDeque<_> = matrices.iter().map(MatrixAxes::pairs).collect();
        let mut jobs = Vec::new();
        let mut queued = HashSet::new();
        let batch_size = self.gpu.as_ref().map_or(BATCH_SIZE, GpuFold::batch_size);
        while let Some(mut pairs) = pending.pop_front() {
            let Some((pair, row, column)) = pairs.next() else {
                continue;
            };
            pending.push_back(pairs);
            if self.pairs.contains_key(&pair) || !queued.insert(pair) {
                continue;
            }
            let column_energy = *self
                .monomers
                .entry(pair.1)
                .or_insert_with(|| folding::monomer(column, &self.params));
            jobs.push(Job {
                pair,
                row,
                column,
                column_energy,
            });
            if jobs.len() == batch_size {
                self.fold_batch(&jobs)?;
                jobs.clear();
                queued.clear();
            }
        }
        self.fold_batch(&jobs)
    }

    fn fold_batch(&mut self, jobs: &[Job<'_>]) -> Result<(), MatrixError> {
        if jobs.is_empty() {
            return Ok(());
        }
        if let Some(gpu) = &self.gpu {
            let energies = gpu.fold(jobs)?;
            self.pairs
                .extend(jobs.iter().map(|job| job.pair).zip(energies));
            return Ok(());
        }
        let params = &self.params;
        let fold = |job: &Job<'_>| {
            (
                job.pair,
                folding::dimer(job.row, job.column, job.column_energy, params),
            )
        };
        if let Some(pool) = self.workers.pool_for(jobs.len())? {
            let results: Vec<_> = pool.install(|| jobs.par_iter().map(fold).collect());
            self.pairs.extend(results);
        } else {
            self.pairs.extend(jobs.iter().map(fold));
        }
        Ok(())
    }
}

pub(crate) fn validate_axis(sequences: &[String]) -> Result<usize, MatrixError> {
    let mut longest = 0;
    for sequence in sequences {
        if sequence.is_empty()
            || !sequence
                .bytes()
                .all(|base| matches!(base, b'A' | b'C' | b'G' | b'T'))
        {
            return Err(MatrixError::InvalidInput(
                "Each fragment must be a non-empty uppercase A/C/G/T sequence",
            ));
        }
        longest = longest.max(sequence.len());
    }
    Ok(longest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approximate_model_rejects_unvalidated_temperatures_before_opening_cuda() {
        for temperature in [f64::NAN, f64::INFINITY, 64.5] {
            assert!(matches!(
                ApproximateMatrixCalculator::new(temperature),
                Err(MatrixError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn approximate_search_limits_are_checked_before_opening_cuda() {
        let defaults = ApproximateOptions::default();
        assert_eq!(
            (
                defaults.intra_gap,
                defaults.inter_gap,
                defaults.max_branches,
                defaults.opposite_gap
            ),
            (6, 6, 0, 0)
        );
        for invalid in [
            ApproximateOptions {
                intra_gap: 31,
                ..defaults
            },
            ApproximateOptions {
                inter_gap: 31,
                ..defaults
            },
            ApproximateOptions {
                max_branches: 12,
                ..defaults
            },
            ApproximateOptions {
                max_branches: 1,
                opposite_gap: 31,
                ..defaults
            },
            ApproximateOptions {
                opposite_gap: 2,
                ..defaults
            },
        ] {
            assert!(matches!(
                ApproximateMatrixCalculator::with_options(37.0, invalid),
                Err(MatrixError::InvalidInput(_))
            ));
        }
        assert!(
            ApproximateOptions {
                intra_gap: 0,
                inter_gap: 30,
                max_branches: 11,
                opposite_gap: 30,
            }
            .validate()
            .is_ok()
        );
    }

    #[test]
    fn ordered_matrix_and_cached_pairs_are_available_without_python() {
        let mut calc = MatrixCalculator::new(37.0, Model::Turner2004, 2).unwrap();
        let rows = ["GAT".into(), "TACA".into(), "GAT".into()];
        let cols = ["ATCG".into(), "AGC".into()];
        let first = calc.matrix(&rows, &cols).unwrap();
        assert_eq!(first.shape(), (3, 2));
        assert_eq!(first.as_slice(), &[-0.6, 0.0, 0.0, 0.0, -0.6, 0.0]);
        assert_eq!(
            calc.matrix(&rows[..1], &cols[..1]).unwrap().into_values(),
            vec![-0.6]
        );
    }

    #[test]
    fn diagonal_filter_checks_rows_columns_and_ties() {
        let axis = ["A".into(), "C".into()];
        let mut calc = MatrixCalculator::new(37.0, Model::Turner2004, 1).unwrap();
        let axes = calc.index_matrix(&axis, &axis).unwrap();
        for (top_right, bottom_left, expected) in [
            (-3.0, -2.0, true),
            (-8.0, -3.0, false), // Diagonal wins in both rows, loses in column 1.
            (-3.0, -8.0, false), // Diagonal wins in both columns, loses in row 1.
            (-5.0, -3.0, false), // Tie in column 1.
        ] {
            let values = HashMap::from([
                ((0, 0), -12.0),
                ((1, 1), -5.0),
                ((0, 1), top_right),
                ((1, 0), bottom_left),
            ]);
            assert_eq!(axes.diagonal_is_strict_minimum(&values), expected);
        }
    }

    #[test]
    fn empty_axes_keep_their_shape_and_validate_the_other_axis() {
        let mut calc = MatrixCalculator::new(37.0, Model::Mathews2004, 1).unwrap();
        assert_eq!(calc.matrix(&[], &["A".into()]).unwrap().shape(), (0, 1));
        assert!(matches!(
            calc.matrix(&["?".into()], &[]),
            Err(MatrixError::InvalidInput(_))
        ));
    }
}
