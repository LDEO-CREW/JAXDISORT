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
- **Caches**: the `cache_asso_leg` argument and its table cache are removed, and so is the cache of the associated
  Legendre recurrence coefficients (they are only computed while tracing); PythonicDISORT's caches of the
  Gauss-Legendre nodes (about 0.2 ms per call) and of the Fourier weights of BC and BDRF functions are kept.
- **Goal: GPUs** (user, 2026-12-12): JAXDISORT is to show excellent GPU acceleration and scaling (`jit` + `vmap` over
  columns, wavelengths and Jacobian tangents). CPU speed matters little: PythonicDISORT and Stamnes' DISORT are only a
  CPU baseline, a sense of how much optimization to push for.
- **Eager calls** (Gate C; user's pick, 2026-12-12): a warm eager call does not retrace; it pays JAX's dispatch, 13 to
  40 us per call of a compiled function and 25 to 120 us per `jax.numpy` operation outside one (here), against 1 to 3
  us per NumPy operation. Speed is judged on one compiled call (solve and evaluation under one `jax.jit`). Of the
  changes that only speed up eager calls, the user kept the arithmetic of `_process_tau` and `_direct_beam` as compiled
  functions (-8% and -3% at the retrieval size, +4 and +11 lines) and rejected compiling the setup blocks with NumPy
  for concrete inputs (-2% there, ~+110 lines) and one compiled function per output function (~+150 lines more).
- **`exprel`** (no JAX equivalent) is a public function of `subroutines.py`.
- **Test tolerances** (user, 2026-12-12): the 1e-12 tolerances of PythonicDISORT's tests (consistency and identity
  checks) are unified to 1e-11, stricter than necessary as they were; with the Jacobi eigensolver of GPUs one
  consistency check reached 2.4e-12 (IotS at the quadrature nodes). Comparisons with Stamnes' DISORT are unchanged.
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

**Cost.** As the superdiagonal block of row block r - 1 is zero in its upper half, the elimination needs only the last
N columns of the inverse of the reduced diagonal block (`Y`), so each layer solves N + 1 right-hand sides, not 2N + 1,
and keeps an NQuad x N factor, not NQuad x NQuad. The solve is differentiated implicitly (`jax.custom_jvp`): the
tangents of the solution solve the same system with the same factorization, so neither the factors nor their tangents
are kept per tangent (see the GPU profile below).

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
  - Compiled kernels accumulate: the whole suite in one process exhausted `vm.max_map_count` (65530 memory mappings)
    and aborted, so `conftest.py` frees them after each test (`jax.clear_caches()`). A long-running process which
    compiles many distinct configurations needs the same.
- **Reference equivalence** (`JAX_reference_test.py`): 40 random configurations over every feature combination agree
  with PythonicDISORT 2.0.1 to 1e-10 relative in every output (all `tau_derivative_order`s, at the quadrature nodes and
  by IotS, actinic fluxes, Fourier errors); in the resonant case (mu0 at a quadrature node) the eigenbasis
  pseudo-inverse agrees with PythonicDISORT's SVD pseudo-inverse to 1.3e-12 in the intensity.
- **GPU** (A100-SXM4-40GB): JAX's default eigensolver for small batched matrices on GPUs is cuSOLVER's Jacobi method
  (residual 1.1e-14 of the norm, against 1.4e-15 for LAPACK). On the retrieval configuration (48 streams, omega up to
  0.99999) the GPU radiances differ from the CPU's (which match PythonicDISORT to 3e-14) by up to 7e-10 relative; the QR
  eigensolver would bring them to 9e-12 at 3% (Jacobians) to 16% (forward) of the throughput. The user kept the default
  as long as intensities stay accurate to 1% (2026-12-12); `JAX_gpu_test.py` bounds GPU against CPU by 1e-7, about the
  accuracy of Stamnes' single-precision DISORT.
- **Gate D, GPU** (`bench/columns.py`, retrieval configuration, A100-SXM4-40GB, idle machine, 2026-12-12, before the
  optimizations below): forward 46 columns/s at batch 1, 260 at 8, 709 at 32, 847 at 64, 997 at 128, 1073 at 256
  (peak 30 GB); 7-column forward-mode Jacobians 32, 117, 154, 160 at 64 (peak 20 GB), out of memory from 128.
  PythonicDISORT: 0.25 s per forward.
- **Gate C, CPU** (12 threads, warm, solve and evaluation of the fluxes and of the intensity at 4 x 5 x 2 points):
  at the retrieval size (48 streams, 16 layers, 32 Fourier modes, NT, IotS) one compiled call takes 207 ms against
  PythonicDISORT's 241 ms, an eager call 220 ms (249 ms before the two compiled functions above); on test problem 8c
  (8 streams, 2 layers, IotS) a compiled call takes 0.31 ms, an eager call 16 ms, PythonicDISORT 2.2 ms.
  `pytest --jaxdisort-mode=bench` times every call of the suite, eager and compiled, against PythonicDISORT.
- **GPU profile** (2026-12-12; JAX profiler traces of the retrieval configuration, kernel times attributed to
  JAXDISORT's jitted functions; XLA cost and memory analyses):
  - One column (22 ms) was bound by kernel launches: 3954 kernels and 4905 device copies per call, the GPU busy less
    than half the time; the 1536-step Legendre recurrence of the NT corrections alone was 3087 kernels and 5 ms.
  - At batch 256 (240 ms, GPU 94% busy) batched small dense linear algebra dominated: block Thomas's LU and triangular
    solves on 48 x 48 blocks 38%, cuSOLVER's Jacobi `eigh` on 24 x 24 blocks 23%, layout transposes about 10%. Roofline
    (XLA's count, which omits the cuSOLVER and cuBLAS calls): 0.55 flop/byte, 0.19 TFLOP/s (2% of the FP64 peak) and
    345 GB/s (22% of the HBM bandwidth): small-matrix kernels, not compute, bound the throughput.
  - A 7-column Jacobian at batch 64 (20 GB of temporaries) was mostly block Thomas's forward-mode tangents: the
    elimination factors of every layer, mode and column for each of the 7 tangents.
- **GPU and CPU optimizations** (user's pick, 2026-12-12; retrieval configuration, outputs within 5e-12 relative):
  block Thomas with N + 1 right-hand sides (GPU forward -11% at batch 256, Jacobian -12%, CPU -8 to -10%; no added
  lines); its implicit differentiation (Jacobian -28% on the GPU and -25% on the CPU, Jacobian memory -41%; +49 lines);
  the Legendre recurrence unrolled 32 times (one column on the GPU 21 to 9 ms; -5% at batch 256; 1 line). Measured and
  rejected: the dense boundary-condition solve (CPU 2 times slower, GPU out of memory at batch 256) and XLA's CUDA graphs
  off (8% slower).
- **GPU scaling after these** (`bench/columns.py`, A100, forward / 7-column Jacobian in columns per second): 16 layers
  113 / 67 at batch 1, 1046 / 252 at 32, 1223 / 268 at 128 (23 GB), forward 1264 at 256; 32 layers 69 / 38, 568 / 129,
  forward 634 at 256; 64 layers 39 / 25, 295 / 65, forward 313 at 128. Throughput scales as 1 / NLayers and saturates
  from batch 32 to 128; memory grows with batch x NLayers. The remaining ceiling is cuSOLVER's and cuBLAS's batched
  small-matrix kernels (about 60% of the GPU time); float32 is Part 2.
