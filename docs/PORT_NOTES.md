# JAXDISORT port notes

JAXDISORT is the JAX port of PythonicDISORT 2.0.1. This file records the decisions behind the port, the
arguments and measurements that support them, and its status, for later work on it.

## Plan and status

| Stage | Content | Status |
|---|---|---|
| Stage 1, Part 1 (`main`) | Feature-for-feature float64 port; traceable by `jit`/`vmap`/`grad`; GPU | In progress (see Verification) |
| Stage 1, Part 2 (branch `f32`) | float32 version, thresholds and tolerances re-tuned against Stamnes' FORTRAN DISORT (single precision, via pyDISORT), and the float64 study | After Part 1 |
| Stage 2 | Retrieval-specific version: top-of-atmosphere radiances only, adaptive layer splitting and merging, the retrieval machinery | Most likely on Part 1, to be confirmed |

## Decisions (2026-12-12)

- **Eigenproblem**: Cholesky + `eigh` (Stamnes, Tsay & Nakajima 1988, JQSRT 39, 415) instead of the nonsymmetric `eig`:
  with `t = sqrt(W mu)`, `X_o = -diag(t) amb diag(1/t)` and `X_e = -diag(t) apb diag(1/t)` are symmetric,
  `X_o = L L^T`, and `eigh(L^T X_e L)` gives `K^2` and `V`; the eigenvectors of `apb @ amb` are `diag(1/t) L^-T V`.
  `X_o` (the odd-parity part, with no l = 0 term) stays positive definite even at omega = 1: smallest margin 0.174
  over the test-suite configurations and 0.124 over the production cloud optics, where a margin of 0 would break the
  Cholesky decomposition. The paper found the route less accurate than Stamnes-Swanson only in single precision;
  JAXDISORT uses it for its real, supported `eigh` derivative.
- **Banded boundary-condition solve** (NLayers >= `use_banded_solver_NLayers`): plain block Thomas, see below.
- **Resonant beam particular solutions** (-1/mu0 within 1e-8 of an eigenvalue): pseudo-inverse in the eigenbasis of the
  Cholesky route (`Q diag(d) Q^-1`, `d_j = 0` on the resonant eigenvalues) instead of PythonicDISORT's SVD
  pseudo-inverse, which would have to run for every pair under `jit`/`vmap`. The other pairs keep the LU solve.
- **Precision**: `jax_enable_x64` is set on import (Part 1 is float64 only).
- **Names**: package `JAXDISORT`, solver `jaxdisort`, alias `pydisort`.
- **Caches**: the `cache_asso_leg` argument and its table cache are removed; the remaining caches are kept only where
  they still save time per call (measured at Gate C).
- **`exprel`** (no JAX equivalent) is a public function of `subroutines.py`.
- **Accuracy yardstick** (user, 2026-12-12): PythonicDISORT is more accurate than required; intensity errors must stay
  far below 1%, and the accuracy of Stamnes' FORTRAN DISORT (single precision) informs what is truly required.

## Block Thomas

PythonicDISORT solves the boundary-condition system of many layers with LAPACK's banded LU with partial pivoting
(`dgbsv`); JAX has no banded solver. Partitioned into NQuad x NQuad blocks (columns: the coefficients of a layer;
rows in PythonicDISORT's order), the system is block tridiagonal. Row block r holds the downward intensity at the
top of layer r and the upward intensity at its bottom (the top and bottom boundary conditions for the first and last
layers), i.e. the intensities incident on layer r. Its subdiagonal block is nonzero only in its upper half and its
superdiagonal block only in its lower half.

**Well-posedness.** The leading block submatrix of order r + 1 is the problem of the slab of layers 0 to r with its
incident intensities prescribed at both faces, which has a unique solution for any finite optical depth. No pivot
block of block Gaussian elimination is therefore singular, and eliminating the block row above is the adding of the
slab above, whose reflection is bounded in the flux norm. Block Thomas (`_block_tridiagonal_solve`: block elimination
from the top without pivoting between block rows, LU with partial pivoting within each diagonal block, two
`lax.scan`s over the layers) is thus always defined.

**Measured accuracy** (`pydisotest/JAX_banded_solver_test.py`, against the solution refined in extended precision;
layer thickness 1e-6 to 1e3, up to 1024 layers, NQuad 4 to 64, omega up to 1 - 1e-6, albedo up to 1, a Hapke BDRF):
backward stable (normwise backward error within 10 machine epsilons or 10 times that of `dgbsv`), and as accurate as
`dgbsv` in every Fourier mode m >= 1. In mode 0 near conservative scattering (condition numbers 1e4 to 4e5) it is up
to about 100 times less accurate than `dgbsv`: errors at worst 1.1e-12, against `dgbsv`'s at worst 2.8e-13. One step
of iterative refinement would recover `dgbsv`'s accuracy and a pivoted block LU would match it by construction; the
user chose plain block Thomas since such errors are far below what radiances need.

## Traceability

- Static (Python values): `NQuad`, `NLeg`, `NFourier`, shapes, boolean options and the user callables. Traced: every
  float input and the evaluation points `tau`, `phi`, `mu` of the output functions.
- Where the inputs are concrete, JAXDISORT makes exactly PythonicDISORT's value-dependent decisions (beam present,
  no delta-M scaling, no isotropic source, NT corrections applicable, Fourier modes that do not scatter or are not
  driven, hemispheres of `mu`), and checks and warns as it does. Where they are traced it takes the general path: a
  traced `I0` is a beam, NT applicability is a mask, both hemispheres are computed at every `|mu|`. Data-dependent
  shapes are replaced by masks with the same results.
- Inside `jax.jit` every `jax.numpy` operation is staged, even on NumPy constants, so its result is a tracer.
  The user's BC and BDRF functions, which may be NumPy functions, must therefore only receive values that were kept as
  NumPy arrays: concrete evaluation points stay NumPy (`_atleast_1d` in each module) for that reason.
- Gradients are kept finite where a branch is not taken (`where` with safe arguments): the no-scattering shortcut, the
  resonant pairs (their matrices are replaced by the identity before the regular solve), the near-singular integrals
  of IotS and NT (`exprel`, Taylor series), square roots at 0 (`_safe_sqrt`) and powers of 0 (`_int_powers`).

## Verification

- **Gate A** (commit 8cbaa08): the 84 ported tests of PythonicDISORT pass on CPU with unchanged tolerances.
- **Block-Thomas gate** (`JAX_banded_solver_test.py`): passes; see above.
- **Gate B, traceability**:
  - `pytest --jaxdisort-mode=jit` (`conftest.py`): every evaluation of an output function in the suite is repeated with
    the float inputs and evaluation points traced under `jax.jit` and must match the eager evaluation to 1e-11 (relative
    to its largest value; XLA fuses the traced computation differently, which changes rounding: up to 3e-12 seen). The
    first run found two bugs, both fixed: NumPy evaluation points were converted with `jax.numpy`, which `jax.jit` stages
    even for constants, so the NumPy BC and BDRF functions of the tests received tracers; and tau = 0 was not exactly the
    delta-scaled top under fused multiply-adds (2e-8 relative error at |mu| = 1e-8). After the fixes the affected modules
    (6, 7, 15, I, IotS, NT, PS: 50 tests) pass; the others passed before.
  - `JAX_autodiff_test.py`: forward mode against central finite differences agrees to 2e-10 to 8e-10 relative (4.5e-8
    for the 48-stream retrieval configuration; bound 1e-6); reverse mode against forward mode (dot-product test) to
    about 1e-16, except 3.6e-11 for the retrieval configuration, whose mode 0 is ill-conditioned (bound 1e-9); `jacfwd`
    against `jacrev` and finite differences column by column; derivatives with respect to tau, phi and mu; the
    autodiff tau-derivative equals the analytic one (`tau_derivative_order = 1`).
  - The whole suite in one process exhausted `vm.max_map_count` (65530 memory mappings) with compiled kernels and
    aborted; `conftest.py` now frees them after each test module (`jax.clear_caches()`).
- Remaining: the full suite in jit and vmap modes after the fixes; `JAX_reference_test.py` in the full suite;
  Gate C (`--jaxdisort-mode=bench`), Gate D (`JAX_gpu_test.py`, `bench/columns.py`).
