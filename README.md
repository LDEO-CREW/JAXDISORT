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
https://pythonic-disort.readthedocs.io/en/latest/, especially its Jupyter Notebook (the Comprehensive Documentation,
whose sections the code's comments cite). Sphinx builds the docstrings of JAXDISORT into HTML: `pip install -r
docs/requirements.txt`, then `make html` in `docs`.
Please cite the Journal of Open Source Software paper of PythonicDISORT, https://doi.org/10.21105/joss.06442,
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

## Differences from PythonicDISORT
* The eigenproblem of each Fourier mode and layer is symmetrized and solved through a Cholesky decomposition and `eigh`
  (Stamnes, Tsay & Nakajima 1988), whose derivative JAX supports, instead of the nonsymmetric `eig`.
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

## Tests
With PyTest and PythonicDISORT 2.0.1 installed (`pip install ".[pytest]"`), run `pytest` in the `pydisotest` directory.
By default it runs `JAX_*_test.py` except `JAX_reference_test.py`; `pytest --jaxdisort-tests=reference` adds
`JAX_reference_test.py` and `pytest --jaxdisort-tests=all` runs every test.
The tests of PythonicDISORT, against a F2PY-wrapped Stamnes' DISORT (version 4.0.99) and on identities, run unchanged
(the Jupyter Notebooks that saved the results of Stamnes' DISORT in `pydisotest/Stamnes_results` are in
PythonicDISORT's repository). The tests `JAX_*_test.py` add:
* `JAX_reference_test.py`: every output against PythonicDISORT, of which JAXDISORT is a port, over random
  configurations of every feature combination;
* `JAX_autodiff_test.py`: forward- and reverse-mode derivatives against finite differences and each other;
* `JAX_banded_solver_test.py`: block Thomas against dense LU and `dgbsv` on DISORT systems;
* `JAX_gpu_test.py` (on a GPU only): the GPU against the CPU, also for batches of columns;
* `JAX_unit_test.py`: `subroutines.exprel` and the Legendre polynomials against SciPy.

`pytest --jaxdisort-mode=jit` and `pytest --jaxdisort-mode=vmap` repeat every evaluation of every test with the inputs
traced under `jax.jit` or `jax.vmap` and check it against the eager evaluation;
`pytest --jaxdisort-mode=bench` times every call of the tests (the solve and an evaluation of its outputs) against
PythonicDISORT, both eager and compiled as one `jax.jit` function of its float inputs.

GitHub Actions does not run on this branch until its tests are re-tuned to float32 (PORT_NOTES, Part 2).

# Installation
* By cloning repository: `pip install .` in the `JAXDISORT` directory (CPU), or `pip install ".[cuda13]"` for NVIDIA GPUs
  (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html) for other platforms).

## Requirements to run JAXDISORT
* Python 3.12+
* `numpy >= 2.2`
* `scipy >= 1.15.0`
* `jax >= 0.12.1`
* (OPTIONAL) `pytest >= 6.2.5` and `PythonicDISORT == 2.0.1` (Required to run the tests, see *Tests*)

## Compatibility
JAXDISORT runs wherever JAX runs, on CPUs and, with the corresponding JAX installation, on GPUs.
It is written and verified in double precision. GPUs with fast double precision (e.g. NVIDIA A100 and H100) suit it
best. On GPUs, JAX's default eigensolver for small matrices (cuSOLVER's Jacobi method) is slightly less accurate than
LAPACK: near conservative scattering, radiances on a GPU can differ from those on a CPU by about 1e-9 relative.
Compiled kernels are cached per configuration (array shapes and options); a process which compiles very many
distinct configurations should call `jax.clear_caches()` from time to time, since each CPU process can hold only a
limited number of memory mappings (`vm.max_map_count` on Linux). Batched Jacobians need much memory: on a 40 GB GPU,
a 7-column Jacobian of 16-layer, 48-stream columns takes about 23 GB per 128 columns.

# Acknowledgements

I acknowledge funding from NSF through the Learning the Earth with Artificial intelligence and Physics (LEAP) 
Science and Technology Center (STC) (Award #2019625) under which this package was initially created.

# References
1) S. Chandrasekhar. 1960. *Radiative Transfer.*

2) Knut Stamnes and S-Chee Tsay and Warren Wiscombe and Kolf Jayaweera. 1988. *Numerically stable algorithm for discrete-ordinate-method radiative transfer in multiple scattering and emitting layered media.* http://opg.optica.org/ao/abstract.cfm?URI=ao-27-12-2502.

3) Stamnes, S.. 1999. *LLLab disort website.* http://www.rtatmocn.com/disort/.

4) Knut Stamnes and Paul Conklin. 1984. *A new multi-layer discrete ordinate approach to radiative transfer in vertically inhomogeneous atmospheres.* https://www.sciencedirect.com/science/article/pii/0022407384900311.

5) W. J. Wiscombe. 1977. *The Delta–M Method: Rapid Yet Accurate Radiative Flux Calculations for Strongly Asymmetric Phase Functions.* https://journals.ametsoc.org/view/journals/atsc/34/9/1520-0469_1977_034_1408_tdmrya_2_0_co_2.xml.

6) J. H. Joseph and W. J. Wiscombe and J. A. Weinman. 1976. *The Delta-Eddington Approximation for Radiative Flux Transfer.* https://journals.ametsoc.org/view/journals/atsc/33/12/1520-0469_1976_033_2452_tdeafr_2_0_co_2.xml.

7) Sykes, J. B.. 1951. *Approximate Integration of the Equation of Transfer.* https://doi.org/10.1093/mnras/111.4.377.

8) Stamnes, Knut and Tsay, Si-Chee and Wiscombe, Warren and Laszlo, Istvan and Einaudi, Franco. 2000. *General Purpose Fortran Program for Discrete-Ordinate-Method Radiative Transfer in Scattering and Emitting Layered Media: An Update of DISORT.*

9) Z. Lin and S. Stamnes and Z. Jin and I. Laszlo and S.-C. Tsay and W.J. Wiscombe and K. Stamnes. 2015. *Improved discrete ordinate solutions in the presence of an anisotropically reflecting lower boundary: Upgrades of the DISORT computational tool.* https://www.sciencedirect.com/science/article/pii/S0022407315000679.

10) Knut Stamnes. 1982. *On the computation of angular distributions of radiation in planetary atmospheres.* https://www.sciencedirect.com/science/article/pii/0022407382900966.

11) T. Nakajima and M. Tanaka. 1988. *Algorithms for radiative intensity calculations in moderately thick atmospheres using a truncation approximation.* https://www.sciencedirect.com/science/article/pii/0022407388900313.

12) Connour, Kyle and Wolff, Michael. 2020. *pyRT_DISORT: A pre-processing front-end to help make DISORT simulations easier in Python.* https://github.com/kconnour/pyRT_DISORT.

13) Arne Dahlback and Knut Stamnes. 1991. *A new spherical model for computing the radiation field available for photolysis and heating at twilight.* https://doi.org/10.1016/0032-0633(91)90061-E.

14) Trefethen, L. N.. 1996. *Finite difference and spectral methods for ordinary and partial differential equations.* https://people.maths.ox.ac.uk/trefethen/pdetext.html.

15) Knut Stamnes and Si-Chee Tsay and Teruyuki Nakajima. 1988. *Computation of eigenvalues and eigenvectors for the discrete ordinate and matrix operator methods in radiative transfer.* https://doi.org/10.1016/0022-4073(88)90107-0.
