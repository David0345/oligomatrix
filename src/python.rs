use numpy::{
    IntoPyArray, PyArray2, PyArray3,
    ndarray::{Array2, Array3},
};
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};

use crate::{
    ApproximateMatrixCalculator, ApproximateOptions, EnergyMatrix, MatrixCalculator, MatrixError,
};

struct GroupInput {
    groups: Vec<Vec<String>>,
    width: usize,
}

impl GroupInput {
    fn read(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let array = value
            .py()
            .import("numpy")?
            .call_method1("asarray", (value,))?;
        let shape: Vec<usize> = array.getattr("shape")?.extract()?;
        let width = match shape.as_slice() {
            [_, width] => *width,
            [0] => 0,
            _ => {
                return Err(PyValueError::new_err(
                    "Expected a 2-D array of sequences (groups, strands)",
                ));
            }
        };
        let array = if array
            .getattr("dtype")?
            .getattr("kind")?
            .extract::<String>()?
            == "S"
        {
            array.call_method1("astype", ("U",))?
        } else {
            array
        };
        Ok(Self {
            groups: array.call_method0("tolist")?.extract()?,
            width,
        })
    }
}

impl From<MatrixError> for PyErr {
    fn from(error: MatrixError) -> Self {
        match error {
            MatrixError::InvalidInput(msg) => PyValueError::new_err(msg),
            MatrixError::Allocation(msg) => PyMemoryError::new_err(msg),
            MatrixError::Runtime(msg) => PyRuntimeError::new_err(msg),
        }
    }
}

fn into_numpy_matrix(py: Python<'_>, matrix: EnergyMatrix) -> PyResult<Bound<'_, PyArray2<f32>>> {
    let array = Array2::from_shape_vec(matrix.shape(), matrix.into_values())
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Approximate DNA folding on CPU or CUDA using Mathews 2004 and min_loop_size=0.
/// Set backend="cpu" for CPU execution. The default backend is "cuda".
/// Reuse the same CPU calculator to cache profiles and ordered pairs. The
/// cache resets when adding a panel would exceed 512 distinct strands.
/// Panels larger than 512 entries bypass the cache.
/// The threads setting controls CPU workers only. Zero selects up to eight logical CPUs.
/// The supported temperatures are 37, 60 and 65 °C.
/// max_branches bounds the number of disjoint side stems on one arm of each
/// transition between successive interstrand contacts (default 0, maximum 11).
/// intra_gap and inter_gap bound unpaired bases on ordinary loop transitions.
/// opposite_gap bounds unpaired bases on the other arm of a branched transition.
#[pyclass]
struct ApproximateEnergyCalculator {
    inner: ApproximateMatrixCalculator,
}

#[pymethods]
impl ApproximateEnergyCalculator {
    #[new]
    #[pyo3(signature = (*, temperature=37.0, max_branches=0, intra_gap=6, inter_gap=6, opposite_gap=0, threads=0, backend="cuda"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        temperature: f64,
        max_branches: i64,
        intra_gap: i64,
        inter_gap: i64,
        opposite_gap: i64,
        threads: u16,
        backend: &str,
    ) -> PyResult<Self> {
        fn nonnegative(value: i64, name: &str) -> PyResult<usize> {
            usize::try_from(value)
                .map_err(|_| PyValueError::new_err(format!("{name} must be a nonnegative integer")))
        }
        let options = ApproximateOptions {
            max_branches: nonnegative(max_branches, "max_branches")?,
            intra_gap: nonnegative(intra_gap, "intra_gap")?,
            inter_gap: nonnegative(inter_gap, "inter_gap")?,
            opposite_gap: nonnegative(opposite_gap, "opposite_gap")?,
        };
        let backend = backend
            .parse()
            .map_err(|_| ApproximateMatrixCalculator::INVALID_BACKEND)?;
        let inner = py.detach(|| {
            ApproximateMatrixCalculator::with_backend(temperature, options, threads.into(), backend)
        })?;
        Ok(Self { inner })
    }

    /// Clear cached CPU profiles and pair energies. Has no effect on CUDA.
    fn clear_cache(&self) {
        self.inner.clear_cache();
    }

    /// Return an independent N × N float32 MFE matrix in kcal/mol.
    /// Each strand in the panel must contain 1–60 uppercase A/C/G/T bases.
    /// The entry at [i, j] is the energy of the ordered pair (panel[i], panel[j]).
    fn matrix<'py>(
        &self,
        py: Python<'py>,
        panel: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let result = py.detach(|| self.inner.matrix(&panel))?;
        into_numpy_matrix(py, result)
    }
}

/// Compute the approximate, ordered MFE matrix for a panel of DNA strands.
/// Choose backend="cpu" or backend="cuda" (default). Only CPU uses threads.
/// With threads=0 the CPU backend uses up to eight available logical CPUs.
/// Use 1–60 uppercase A/C/G/T bases per strand and a temperature of 37, 60 or 65 °C.
/// Returns a square float32 array in kcal/mol. Reuse ApproximateEnergyCalculator
/// to share initialization and, on CPU, cached pairs across calls.
/// The branch and gap settings have the same meaning as on ApproximateEnergyCalculator.
#[pyfunction]
#[pyo3(signature = (panel, *, temperature=37.0, max_branches=0, intra_gap=6, inter_gap=6, opposite_gap=0, threads=0, backend="cuda"))]
#[allow(clippy::too_many_arguments)]
fn approximate_energy_matrix<'py>(
    py: Python<'py>,
    panel: Vec<String>,
    temperature: f64,
    max_branches: i64,
    intra_gap: i64,
    inter_gap: i64,
    opposite_gap: i64,
    threads: u16,
    backend: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    ApproximateEnergyCalculator::new(
        py,
        temperature,
        max_branches,
        intra_gap,
        inter_gap,
        opposite_gap,
        threads,
        backend,
    )?
    .matrix(py, panel)
}

#[pyclass]
struct EnergyCalculator {
    inner: MatrixCalculator,
}

#[pymethods]
impl EnergyCalculator {
    #[new]
    #[pyo3(signature = (*, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu"))]
    fn new(
        py: Python<'_>,
        temperature: f64,
        min_loop_size: i64,
        model: &str,
        threads: u16,
        backend: &str,
    ) -> PyResult<Self> {
        if min_loop_size != 0 {
            return Err(PyValueError::new_err(
                "This implementation supports min_loop_size=0",
            ));
        }
        let model = model.parse()?;
        let backend = backend.parse()?;
        let inner = py.detach(|| {
            MatrixCalculator::with_backend(temperature, model, threads.into(), backend)
        })?;
        Ok(Self { inner })
    }

    /// Return an independent row-major float32 matrix of minimum free energies (kcal/mol).
    fn matrix<'py>(
        &mut self,
        py: Python<'py>,
        rows: Vec<String>,
        columns: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let result = py.detach(|| self.inner.matrix(&rows, &columns))?;
        into_numpy_matrix(py, result)
    }

    /// Compute matching groups in parallel. Optionally keep only strict row and column diagonal minima.
    #[pyo3(signature = (rows, columns=None, *, diagonal_min_only=false))]
    fn matrices<'py>(
        &mut self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        columns: Option<&Bound<'py, PyAny>>,
        diagonal_min_only: bool,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let rows = GroupInput::read(rows)?;
        let partners = columns.map(GroupInput::read).transpose()?;
        let columns = partners.as_ref().unwrap_or(&rows);
        if diagonal_min_only && rows.width != columns.width {
            return Err(PyValueError::new_err(
                "diagonal_min_only requires square matrices",
            ));
        }
        let array = py.detach(|| -> Result<_, MatrixError> {
            let matrices = self
                .inner
                .matrices(&rows.groups, &columns.groups, diagonal_min_only)?;
            let shape = (matrices.len(), rows.width, columns.width);
            let values = matrices.into_iter().flat_map(|m| m.into_values()).collect();
            Array3::from_shape_vec(shape, values)
                .map_err(|error| MatrixError::Allocation(error.to_string()))
        })?;
        Ok(array.into_pyarray(py))
    }
}

/// Build one matrix. Reuse EnergyCalculator to cache pairs across calls.
#[pyfunction]
#[pyo3(signature = (rows, columns, *, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu"))]
#[allow(clippy::too_many_arguments)]
fn energy_matrix<'py>(
    py: Python<'py>,
    rows: Vec<String>,
    columns: Vec<String>,
    temperature: f64,
    min_loop_size: i64,
    model: &str,
    threads: u16,
    backend: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    EnergyCalculator::new(py, temperature, min_loop_size, model, threads, backend)?
        .matrix(py, rows, columns)
}

/// Return a float32 stack of MFE matrices for matching rows and columns of two sequence arrays.
#[pyfunction]
#[pyo3(signature = (rows, columns=None, *, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu", diagonal_min_only=false))]
#[allow(clippy::too_many_arguments)]
fn energy_matrices<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    columns: Option<&Bound<'py, PyAny>>,
    temperature: f64,
    min_loop_size: i64,
    model: &str,
    threads: u16,
    backend: &str,
    diagonal_min_only: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    EnergyCalculator::new(py, temperature, min_loop_size, model, threads, backend)?.matrices(
        py,
        rows,
        columns,
        diagonal_min_only,
    )
}

#[pymodule]
fn oligomatrix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OPENMP_ENABLED", false)?;
    m.add_class::<ApproximateEnergyCalculator>()?;
    m.add_class::<EnergyCalculator>()?;
    m.add_function(wrap_pyfunction!(approximate_energy_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(energy_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(energy_matrices, m)?)?;
    Ok(())
}
