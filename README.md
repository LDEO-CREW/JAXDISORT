[![Run PyTests](https://github.com/LDEO-CREW/JAXDISORT/actions/workflows/continuous_integration.yml/badge.svg)](https://github.com/LDEO-CREW/JAXDISORT/actions/workflows/continuous_integration.yml)

# Introduction
JAXDISORT is the [JAX](https://github.com/jax-ml/jax) port of [PythonicDISORT](https://github.com/LDEO-CREW/Pythonic-DISORT)
2.0.1, a Discrete Ordinates Solver for the (1D) Radiative Transfer Equation
in a plane-parallel, horizontally homogeneous atmosphere, with optional pseudo-spherical correction for a low sun,
based on Stamnes' FORTRAN DISORT. JAXDISORT has every feature of PythonicDISORT and the same interface, and adds:

* **Automatic differentiation**: every output (fluxes, intensities, at the quadrature nodes or at arbitrary polar angles,
  and their analytic `tau`-derivatives and antiderivatives) is differentiable, in forward and reverse mode
  (`jax.jvp`, `jax.jacfwd`, `jax.vjp`, `jax.jacrev`, `jax.grad`), with respect to every float input
  (optical depths, single-scattering albedos, phase function moments, `f_arr`, `mu0`, `I0`, `phi0`, sources,
  boundary conditions, BDRF modes, radii) and to the evaluation points `tau`, `phi` and `mu`.
* **Compilation and batching**: the solver runs as XLA-compiled kernels, and many atmospheric columns
  (or wavelengths, or Jacobian columns) can be solved at once with `jax.vmap`, on CPUs or GPUs.

JAXDISORT computes in double precision (`import JAXDISORT` enables `jax_enable_x64`).

You may contact me, Dion, through dh3065@columbia.edu.

# Documentation
The mathematics, inputs and outputs are those of PythonicDISORT: see its documentation,
https://pythonic-disort.readthedocs.io/en/latest/, and the accompanying Jupyter Notebook `docs/Pythonic-DISORT.ipynb`.
Please cite the Journal of Open Source Software paper of PythonicDISORT [1], https://doi.org/10.21105/joss.06442,
if you use JAXDISORT. The decisions and verification of the port are recorded in `docs/PORT_NOTES.md`.

## Usage
Called eagerly, `jaxdisort` (also available as `pydisort`) is a drop-in replacement for PythonicDISORT's `pydisort`:
```python
import JAXDISORT
mu_arr, flux_up, flux_down, u0, u = JAXDISORT.jaxdisort(tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad)
```
Eager calls pay JAX's dispatch for every operation. To compile (for speed), differentiate or batch, transform a
function which calls `jaxdisort` and evaluates its outputs (the output functions themselves cannot be returned from
`jax.jit`):
```python
import jax
import numpy as np
from math import pi
import JAXDISORT

NQuad = 48
mu_views, phi_views = np.linspace(0.2, 1, 24), np.array([0.0, 1.0])

def toa_radiances(tau_arr, omega_arr, Leg_coeffs_all):
    u = JAXDISORT.jaxdisort(
        tau_arr, omega_arr, Leg_coeffs_all, 0.8, pi, 0.0, NQuad,
        f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF=[0.06], NFourier=32, interpolate_mu=True,
    )[-1]
    return u(mu_views, 0.0, phi_views)

jacobian = jax.jit(jax.jacfwd(toa_radiances, argnums=(0, 1)))   # With respect to tau_arr and omega_arr
columns = jax.jit(jax.vmap(toa_radiances))                       # Many columns at once, e.g. on a GPU
```
Inside `jax.jit`, `jax.vmap` and the derivatives the inputs are traced, so:
* the input checks and warnings of `jaxdisort` and its output functions apply only to values that are not traced;
* a traced `I0` is taken to be a beam, so `mu0` must then be valid (pass `I0=0` as a Python or NumPy value for no beam);
* BC and BDRF functions are called with NumPy arrays where their arguments are not traced (so NumPy functions work),
  and must be traceable by JAX where they are (e.g. a BDRF function with a traced `mu0`).

## Performance
A compiled function is reused when the same function object is called again with the same array shapes and options;
new values of traced inputs reuse it, anything else compiles anew (a few seconds per program). On an A100 GPU
(22 streams, 10 layers, fluxes only), an eager call takes 27 ms per column, against 0.013 ms per column for 256
columns in one compiled call. For a run over many columns:
* Compile one function, e.g. `jax.jit(jax.vmap(f))`, once, where `f` calls `jaxdisort` and evaluates its outputs.
  A new `jax.jit` per call, or a function created anew per chunk of data, recompiles every time.
* Pass everything that varies between columns as arguments (optical properties, `mu0`, `I0`, evaluation points).
  Arrays that `f` captures are compiled in as constants.
* Keep shapes and options fixed: `NQuad`, `NLeg`, `NFourier`, the flags, the batch size (pad the last batch) and the
  number of layers. Group columns by their number of layers, or split layers into equal sublayers to reach a common
  number (the same atmosphere; layers of zero thickness are not allowed).
* Select the columns to solve (e.g. sun above the horizon) with NumPy before batching.
* A process that compiles very many distinct configurations, such as the test suite, should call `jax.clear_caches()`
  from time to time: each process can hold only a limited number of memory mappings (`vm.max_map_count` on Linux).
* Batched Jacobians need much memory: on a 40 GB GPU, a 7-column Jacobian of 16-layer, 48-stream columns takes about
  23 GB per 128 columns.

On CPUs, run one single-threaded process per physical core, each with its own columns:
* Set `XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"` and pin each process to its own
  core (e.g. with `taskset`). XLA's threads do not speed up a column (48 streams, 16 layers: 0.23 s per column with 12
  threads, 0.17 s with one), and unpinned multithreaded processes slow each other down many times over.
* Such processes scale nearly linearly: on 6 cores each kept 92% to 99% of its speed alone. Hyperthreads added 11% to
  21% in all.
* Batching only spares the cost of each call: for columns of 22 streams and 10 layers (fluxes only), batches of 8 or
  more are 40% faster (0.5 ms per column); for columns of 48 streams and 16 layers, one column per call is fastest.
* Each process compiles its functions, 5 to 20 s each on one core. With JAX's persistent compilation cache
  (`jax.config.update("jax_compilation_cache_dir", ...)` on a shared file system, one directory per type of CPU),
  processes started after the first has compiled load them in under a second.
* For columns of 48 streams and 16 layers, one A100 at batch 128 did the work of about 225 CPU cores (radiances) or
  315 (their 7-column Jacobian).

### Performance bottlenecks (work in progress)
For a large run (many columns on many CPU cores or GPUs), measured on the retrieval configuration of `bench/columns.py`
(48 streams, 16 layers, 32 Fourier modes, NT corrections, radiances in 48 directions); details in `docs/PORT_NOTES.md`.
* CPUs: no bottleneck found. Throughput grows with the number of cores, so a run costs, per column, 0.17 s (forward) or
  1.05 s (7-column Jacobian) of one core. Scaling beyond 6 cores, e.g. on the shared memory of a large node, is not yet
  measured.
* GPUs: the throughput of each GPU saturates between batches of 32 and 128 (A100: about 1,250 columns per second
  forward, 280 Jacobians), bound by batched linear algebra on small matrices. Block Thomas's LU and triangular solves
  on 48 x 48 blocks take about 40% of the time, the eigen step about a third (cuSOLVER's Jacobi `eigh` on 24 x 24
  blocks 25%), and layout transposes around these calls about 10%. The vendor routines stream every stage through
  memory, so the GPU reaches a few percent of its float64 peak.
* Jacobians (forward mode, 7 columns) take 4.4 times the forward model on the GPU and 6 times on a CPU core, about half
  of it in the derivatives of the eigen step.
* Memory grows with batch x number of layers (a 7-column Jacobian of 128 columns: 23 GB), but throughput saturates
  first, so a smaller batch costs little.
* Compilation is paid once per configuration and process (5 to 20 s on one CPU core, under a second from the persistent
  cache), so it matters only for runs with many configurations, e.g. columns grouped by many numbers of layers.

Work in progress:
* Custom GPU kernels (Triton, through Pallas) for block Thomas (all layers in one kernel, the blocks kept on chip) and
  for the eigen step (Cholesky and Jacobi on chip), swappable with the JAX implementation: estimated 20% to 35% faster
  at large batches and more at batch 1 (not yet measured). With them, a derivative rule for the whole eigen step,
  which would replace the triangular solves of its tangents by matrix products.
* float32 with the eigenproblems in float64 (branch `f32`, deferred): 20% to 36% faster on an A100 at batches of 32
  or more, radiances within 1e-4 of float64; it matters most on GPUs with slow float64.

## Differences from PythonicDISORT
* The eigenproblem of each Fourier mode and layer is symmetrized and solved through a Cholesky decomposition and `eigh`
  [2], whose derivative JAX supports, instead of the nonsymmetric `eig`.
* For `NLayers >= use_banded_solver_NLayers`, the boundary-condition system is solved by block Thomas over the layers
  instead of LAPACK's banded LU (`dgbsv`), which JAX does not have; any threshold is accepted (PythonicDISORT requires
  at least 3). It is backward stable; in the Fourier mode 0 of nearly conservative scattering it is up to about 100
  times less accurate than `dgbsv` (errors at worst about 1e-12).
* Particular solutions of the direct beam which are resonant (`-1/mu0` within 1e-8 of an eigenvalue, e.g. `mu0` at a
  quadrature node) use a pseudo-inverse in the eigenbasis instead of an SVD pseudo-inverse.
* The `cache_asso_leg` argument is removed (it never changed the results).
* Outputs are JAX arrays; scalar outputs, such as the Fourier error, are 0-d arrays.
* `subroutines.exprel` is added. `blackbody_contrib_to_BCs` and `generate_s_poly_coeffs`, which integrate with SciPy,
  remain NumPy functions which JAX cannot trace.

## Tests and examples
With PyTest and PythonicDISORT 2.0.1 installed (`pip install ".[pytest]"`), run `pytest` in the `pydisotest` directory.
The tests of PythonicDISORT, against a F2PY-wrapped Stamnes' DISORT (version 4.0.99) and on identities, run unchanged
(their Jupyter Notebooks, which double up as examples, are those of PythonicDISORT). The tests `JAX_*_test.py` add:
* `JAX_reference_test.py`: every output against PythonicDISORT, of which JAXDISORT is a port, over random
  configurations of every feature combination;
* `JAX_autodiff_test.py`: forward- and reverse-mode derivatives against finite differences and each other;
* `JAX_banded_solver_test.py`: block Thomas against dense LU and `dgbsv` on DISORT systems;
* `JAX_gpu_test.py` (on a GPU only): the GPU against the CPU, also for batches of columns.

`pytest --jaxdisort-mode=jit` and `pytest --jaxdisort-mode=vmap` repeat every evaluation of every test with the inputs
traced under `jax.jit` or `jax.vmap` and check it against the eager evaluation;
`pytest --jaxdisort-mode=bench` times every call of the tests (the solve and an evaluation of its outputs) against
PythonicDISORT, both eager and compiled as one `jax.jit` function of its float inputs. The traced modes compile one
program per evaluation of every call, thousands in all, since the tests sweep shapes and options; `conftest.py` keeps
them in a persistent cache (`~/.cache/jaxdisort_compilation`, or `$JAXDISORT_COMPILATION_CACHE`), which speeds up
reruns until the code changes.

# Installation
* By cloning repository: `pip install .` in the `JAXDISORT` directory (CPU), or `pip install ".[cuda13]"` for NVIDIA GPUs
  (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other platforms).

## Requirements to run JAXDISORT
* Python 3.12+
* `numpy >= 2.2`
* `scipy >= 1.15.0`
* `jax >= 0.12.1`
* (OPTIONAL) `pytest >= 6.2.5` and `PythonicDISORT == 2.0.1` (Required to run the tests, see *Tests and examples*)

## Compatibility
JAXDISORT runs wherever JAX runs, on CPUs and, with the corresponding JAX installation, on GPUs.
It is written and verified in double precision. GPUs with fast double precision (e.g. NVIDIA A100 and H100) suit it
best. On GPUs, JAX's default eigensolver for small matrices (cuSOLVER's Jacobi method) is slightly less accurate than
LAPACK: near conservative scattering, radiances on a GPU can differ from those on a CPU by about 1e-9 relative.

# Acknowledgements

I acknowledge funding from NSF through the Learning the Earth with Artificial intelligence and Physics (LEAP) 
Science and Technology Center (STC) (Award #2019625) under which this package was initially created.

# References
1) Ho, Dion J. X. 2024. *PythonicDISORT: A Python reimplementation of the Discrete Ordinate Radiative Transfer package DISORT.* Journal of Open Source Software, 9(103), 6442. https://doi.org/10.21105/joss.06442.
2) Stamnes, K., Tsay, S.-C. and Nakajima, T. 1988. *Computation of eigenvalues and eigenvectors for the discrete ordinate and matrix operator methods in radiative transfer.* Journal of Quantitative Spectroscopy and Radiative Transfer, 39(5), 415-419. https://doi.org/10.1016/0022-4073(88)90107-0.
