[![Run PyTests](https://github.com/LDEO-CREW/JAXDISORT/actions/workflows/continuous_integration.yml/badge.svg)](https://github.com/LDEO-CREW/JAXDISORT/actions/workflows/continuous_integration.yml)

**Branch `retrieval`**: JAXDISORT as on `main`, and the retrieval of cloud droplet effective-radius profiles r_e(τ) from
multi-band, multi-angle reflectances at the top of the atmosphere (an observing-system simulation on VOCALS-REx in-situ
profiles). `JAXDISORT.retrieval_oe` holds the forward model on `jaxdisort`, optimal estimation by Levenberg-Marquardt,
the hybrid node selection and the posterior diagnostics, with `layers`, `optics_table`, `noise_model`, `vocals_io`,
`osse_config` and `runtime_setup`. The scripts in `scripts/` run one profile end to end (`retrieval_worker.py`), make
the truth radiances (`generate_osse_radiances.py`) and analyze and plot the results; `pip install ".[retrieval]"` adds
what they need. The method is in `docs/RETRIEVAL.md`; status, decisions and measurements are in `docs/PORT_NOTES.md`,
*Stage 2*. `pytest pydisotest/retrieval_test.py` runs the retrieval test, the 12 test profiles end to end, which needs
the workspace data.

# Introduction
JAXDISORT is the JAX port of [PythonicDISORT](https://github.com/LDEO-CREW/Pythonic-DISORT)
2.0.3, a Discrete Ordinates Solver for the (1D) Radiative Transfer Equation
in a plane-parallel, horizontally homogeneous atmosphere, with optional pseudo-spherical correction for a low sun,
based on Stamnes' FORTRAN DISORT. JAXDISORT has every feature of PythonicDISORT and the same interface, and adds:

* **Automatic differentiation**: every output (fluxes, intensities, at the quadrature nodes or at arbitrary polar angles,
  and their analytic `tau`-derivatives and antiderivatives) is differentiable, in forward and reverse mode
  (`jax.jvp`, `jax.jacfwd`, `jax.vjp`, `jax.jacrev`, `jax.grad`), with respect to every float input
  (optical depths, single-scattering albedos, phase function moments, `f_arr`, `mu0`, `I0`, `phi0`, sources,
  boundary conditions, BDRF modes, radii) and to the evaluation points `tau`, `phi` and `mu`.
* **Compilation and batching**: the solver runs as XLA-compiled kernels, and many atmospheric columns
  (or wavelengths, or Jacobian columns) can be solved at once with `jax.vmap`, on CPUs or GPUs.

JAXDISORT computes in double precision (`import JAXDISORT` enables `jax_enable_x64`); a single-precision branch is under
consideration.

You may contact me, Dion, through dh3065@columbia.edu.

# Documentation
The mathematics, inputs and outputs are largely those of PythonicDISORT: see its documentation,
https://pythonic-disort.readthedocs.io/en/latest/, especially its Jupyter Notebook (the Comprehensive Documentation,
whose sections the code's comments cite).
Please cite the Journal of Open Source Software paper of PythonicDISORT [1], https://doi.org/10.21105/joss.06442,
if you use JAXDISORT since the mathematics is almost all from PythonicDISORT.

## Usage
Called eagerly, `jaxdisort` (also available as `pydisort`) is a drop-in replacement for PythonicDISORT's `pydisort`:
```python
import JAXDISORT
mu_arr, flux_up, flux_down, u0, u = JAXDISORT.jaxdisort(tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad)
```
Eager calls pay JAX's dispatch for every operation. To compile (for speed), differentiate, or batch, define a
function that calls `jaxdisort` AND evaluates its outputs (the output functions themselves cannot be returned from
`jax.jit`):
```python
import jax
import numpy as np
from math import pi
import JAXDISORT

NQuad = 48
mu_views, phi_views = np.linspace(0.2, 1, 24), np.array([0.0, 1.0])

def toa_radiances(tau_arr, omega_arr, Leg_coeffs_all):
    """Radiances at the top of the atmosphere of one column, at 24 polar angles and 2 azimuths: shape (24, 2)."""
    u = JAXDISORT.jaxdisort(
        tau_arr, omega_arr, Leg_coeffs_all, 0.8, pi, 0.0, NQuad,
        f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF=[0.06], NFourier=32, interpolate_mu=True,
    )[-1]
    return u(mu_views, 0.0, phi_views)

# A function of the same inputs as toa_radiances, returning the derivatives of its radiances with respect to tau_arr
# and omega_arr: two arrays of shape (24, 2, NLayers). Compiled on its first call
toa_jacobian = jax.jit(jax.jacfwd(toa_radiances, argnums=(0, 1)))
# A function computing the radiances of B columns at once, e.g. on a GPU: each input of toa_radiances gains a leading
# axis of length B; output shape (B, 24, 2). Compiled on its first call, and whenever B changes
toa_radiances_batched = jax.jit(jax.vmap(toa_radiances))
```
Inside `jax.jit`, `jax.vmap` and the derivatives the inputs are traced, so:
* the input checks and warnings of `jaxdisort` and its output functions apply only to values that are not traced;
* a traced `I0` is taken to be a beam, so `mu0` must then be valid (pass `I0=0` as a Python or NumPy value for no beam);
* BC and BDRF functions are called with NumPy arrays where their arguments are not traced (so NumPy functions work),
  and must be traceable by JAX where they are (e.g. a BDRF function with a traced `mu0`).

## Performance
A compiled function is reused when the same function object is called again with the same array shapes and options,
whatever the values of its traced inputs; anything else compiles anew (a few seconds per program). On an A100 GPU
(22 streams, 10 layers, `only_flux=True`), an eager call takes 24 ms per column, against 0.014 ms per column for 256
columns in one compiled call. For a run over many columns:
* Pass as arguments only what varies between columns (optical properties, `mu0`, `I0`, evaluation points); let the
  rest be compiled in as constants.
* Keep shapes and options fixed: `NQuad`, `NLeg`, `NFourier`, the flags, the batch size (pad the last batch) and the
  number of layers. Group columns by their number of layers, or split layers into equal sublayers to reach a common
  number.
* Select the columns to solve with NumPy before batching (see the example below).
* A process that compiles very many distinct configurations, such as the test suite, should call `jax.clear_caches()`
  from time to time: each process can hold only a limited number of memory mappings (`vm.max_map_count` on Linux).
* Batched Jacobians need a lot of memory, growing with batch x number of layers: a 7-parameter Jacobian of 128 columns
  (48 streams, 16 layers) takes about 23 GB. Throughput saturates before that (see below), so a smaller batch costs
  little.

For example, the upward flux at the top and the downward flux at the bottom of many columns:
```python
import jax
import numpy as np
from math import pi
import JAXDISORT

NQuad, NLayers, NColumns, B = 16, 10, 1000, 256    # B: the batch size

def fluxes(tau_arr, omega_arr, Leg_coeffs_all, mu0):
    """Upward flux at the top and downward (diffuse + direct) flux at the bottom of one column: shape (2,)."""
    flux_up, flux_down = JAXDISORT.jaxdisort(tau_arr, omega_arr, Leg_coeffs_all, mu0, pi, 0.0, NQuad, only_flux=True)[1:3]
    diffuse_down, direct_down = flux_down(tau_arr[-1])
    return jax.numpy.stack([flux_up(0.0), diffuse_down + direct_down])

# The fluxes of B columns at once: each input gains a leading axis of length B; output shape (B, 2)
fluxes_batched = jax.jit(jax.vmap(fluxes))

rng = np.random.default_rng(0)
tau_arr = np.cumsum(rng.uniform(0.1, 2, (NColumns, NLayers)), axis=1)
omega_arr = rng.uniform(0.5, 0.99, (NColumns, NLayers))
Leg_coeffs_all = rng.uniform(0.7, 0.9, (NColumns, NLayers, 1)) ** np.arange(NQuad)   # Henyey-Greenstein
mu0 = rng.uniform(-1, 1, NColumns)                          # Pretend that some columns are at night

cols = np.flatnonzero(mu0 > 0)                              # Sun above the horizon
cols = np.pad(cols, (0, -cols.size % B), mode="edge")       # Pad the last batch with its last column
out = np.full((NColumns, 2), np.nan)                        # NaN where the sun is down
for i in np.split(cols, cols.size // B):
    out[i] = fluxes_batched(tau_arr[i], omega_arr[i], Leg_coeffs_all[i], mu0[i])
```

On CPUs, run one single-threaded process PER HARDWARE THREAD, each with its own columns:
* Pin each process to its own hardware thread (e.g. with `taskset -c`), which makes it single-threaded -- it is most
  efficient to use one thread to resolve one column (assuming thread-saturation). On 6 cores each process maintained
  92% to 99% of the sequential speed (NOT stress-tested), and two processes per core (one per hyperthread) raised the
  total by 11% to 21%, at the cost of twice the memory and 1.8 times the time per column.
  Unpinned processes must at least set `OPENBLAS_NUM_THREADS=1`, or the
  threads of OpenBLAS (which runs JAX's LAPACK calls) will cause stalls due to oversubscription.
* Batching largely just removes the overhead of each call: for columns of 22 streams and 10 layers (fluxes only),
  batches of 8 or more are 40% faster (0.5 ms per column); for columns of 48 streams and 16 layers, one column per call is fastest.
* Each process compiles its functions (5 to 20 s each on one core) unless another has cached them: give all processes
  the same `jax.config.update("jax_compilation_cache_dir", path)` and the load will take less than a second.
* For columns of 48 streams and 16 layers, one A100 at batch 128 did the work of about 225 CPU cores (for radiances) or
  315 (for 7-parameter Jacobian).

### Performance bottlenecks
For a large run (many columns on many CPU cores or GPUs), measured on the retrieval configuration of
`pydisotest/JAX_throughput.py` (48 streams, 16 layers, 32 Fourier modes, NT corrections, radiances in 48 directions);
details in `docs/PORT_NOTES.md`.
* CPUs: none found for now; throughput grows proportionally to the number of cores (see above).
* GPUs: throughput saturates between batches of 32 and 128 on a 40 GB A100,
  bound by batched linear algebra on small matrices. Block Thomas (LU and triangular solves on 48 x 48 blocks) uses
  about 40% of the computational time, the eigen step about a third (cuSOLVER's Jacobi `eigh` on 24 x 24 blocks 25%),
  and layout transposes around these calls about 10%. Matrices this small have a low arithmetic intensity
  (about 2 flop/byte for a 48 x 48 LU, one-third of A100's double-precision ridge point), so even one pass
  over them is memory-bound, and cuSOLVER and cuBLAS make many. By XLA's count, which leaves out the cuSOLVER
  and cuBLAS calls (and so undercounts), it performs 0.19 TFLOP/s of double-precision arithmetic, 2% of the
  A100's maximum (9.7 TFLOP/s), and moves 345 GB/s through its memory, 22% of the maximum (1,555 GB/s).
* Jacobians (forward mode, 7 parameters) take 4.4 times the forward model on the GPU and 6 times on a CPU core,
  about half of it in the derivatives of the eigen step.

Work in progress:
* Custom GPU kernels (Triton, through Pallas) for block Thomas (all layers in one kernel, the blocks kept on chip) and
  for the eigen step (Cholesky and Jacobi on chip), swappable with the JAX implementation: estimated 20% to 35% faster
  at large batches and more at batch 1. Additionally, an optimized derivative rule for the eigen step.
* float32 with the eigenproblems in float64 (branch `f32`, deferred): 17% to 36% faster on an A100 at batches of 32
  or more, radiances within 1e-4 of float64; it matters most on GPUs with slow float64.

## Differences from PythonicDISORT
* The eigenproblem of each Fourier mode and layer is symmetrized and solved through a Cholesky decomposition and `eigh`
  [2], whose derivative JAX supports, instead of the nonsymmetric `eig`.
* For `NLayers >= use_banded_solver_NLayers`, the boundary-condition system is solved by block Thomas over the layers
  instead of LAPACK's banded LU (`dgbsv`), which JAX does not have; any threshold is accepted (PythonicDISORT requires
  at least 3). In the Fourier mode 0 of nearly conservative scattering it is up to about 100
  times less accurate than `dgbsv` (but the errors remain negligible: max 1e-12).
* The `cache_asso_leg` argument is removed (jit-compilation effectively caches).
* Outputs are JAX arrays; scalar outputs, such as the Fourier error, are 0-d arrays.
* Added `subroutines.exprel` (JAX port of `scipy.special.exprel`).
* `blackbody_contrib_to_BCs` and `generate_s_poly_coeffs`, which integrate with SciPy, remain NumPy functions that JAX
  cannot trace (*swap to other integration methods?*).

## Tests
With PyTest and PythonicDISORT 2.0.3 installed (`pip install ".[pytest]"`), run `pytest` in the `pydisotest` directory.
By default it runs `JAX_*_test.py` except `JAX_reference_test.py` (takes a long time), and on this branch the fast tests
of the retrieval (`layers_test.py`, `retrieval_oe_test.py`); `pytest --jaxdisort-tests=reference` adds
`JAX_reference_test.py` and `pytest --jaxdisort-tests=all` runs every test, including those of PythonicDISORT and the
retrieval test.
The tests `JAX_*_test.py` add:
* `JAX_reference_test.py`: every output against PythonicDISORT, of which JAXDISORT is a port, over random
  configurations of every feature combination;
* `JAX_autodiff_test.py`: forward- and reverse-mode derivatives against finite differences and each other;
* `JAX_banded_solver_test.py`: block Thomas against dense LU and `dgbsv` on DISORT systems;
* `JAX_gpu_test.py` (on a GPU only): the GPU against the CPU, also for batches of columns;
* `JAX_unit_test.py`: `subroutines.exprel` and the Legendre polynomials against SciPy.

Users may also run `pytest --jaxdisort-mode=jit` and `pytest --jaxdisort-mode=vmap` to repeat every evaluation of every test 
with the input traced under `jax.jit` or `jax.vmap` (to check it against the eager evaluation). In addition, 
`pytest --jaxdisort-mode=bench` times every call of the tests (the solve and an evaluation of its outputs) against
PythonicDISORT, both eager and compiled as one `jax.jit` function of its float inputs. The traced modes compile one
program per evaluation of every call, thousands in all since the tests sweep shapes and options, and so take a while;
`conftest.py` keeps them in a persistent cache (`~/.cache/jaxdisort_compilation`, or `$JAXDISORT_COMPILATION_CACHE`)
for faster reruns.

GitHub Actions runs the default selection, eagerly; it has no GPU, so `JAX_gpu_test.py` is skipped there.

# Installation
* By cloning the repository: `pip install .` in the `JAXDISORT` directory (CPU), or `pip install ".[cuda13]"` for NVIDIA GPUs
  (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other platforms).

## Requirements to run JAXDISORT
* Python 3.12+
* `numpy >= 2.2`
* `scipy >= 1.15.0`
* `jax >= 0.12.1`
* (OPTIONAL) `pytest >= 6.2.5` and `PythonicDISORT == 2.0.3` (Required to run the tests, see *Tests*)

## Compatibility
JAXDISORT runs wherever JAX runs, on CPUs and, with the corresponding JAX installation, on GPUs.
GPUs with efficient double precision (e.g. NVIDIA A100 and H100) suit it best. On GPUs, JAX's default eigensolver for
small matrices (cuSOLVER's Jacobi method) is slightly less accurate than LAPACK: near conservative
scattering, radiances on a GPU can differ from those on a CPU by about 1e-9 relative.

# Verification
This port was written by Claude Opus 5.5. It is verified by the test suite (see *Tests*: every test of
PythonicDISORT, every output against PythonicDISORT in randomized configurations, 
derivatives against finite differences). Its codebase has not been thoroughly human-reviewed, 
though I will do that over time. **JAXDISORT remains a work in progress.** 
Opus' work and my decisions are logged in `docs/PORT_NOTES.md`.

# References
1) Ho, Dion J. X. 2024. *PythonicDISORT: A Python reimplementation of the Discrete Ordinate Radiative Transfer package DISORT.* Journal of Open Source Software, 9(103), 6442. https://doi.org/10.21105/joss.06442.
2) Stamnes, K., Tsay, S.-C. and Nakajima, T. 1988. *Computation of eigenvalues and eigenvectors for the discrete ordinate and matrix operator methods in radiative transfer.* Journal of Quantitative Spectroscopy and Radiative Transfer, 39(5), 415-419. https://doi.org/10.1016/0022-4073(88)90107-0.
