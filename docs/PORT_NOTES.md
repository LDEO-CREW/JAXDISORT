# JAXDISORT port notes

JAXDISORT is the JAX port of PythonicDISORT 2.0.3 (of 2.0.2 until 2026-12-16, of 2.0.1 until 2026-12-15). This file records the decisions behind the port, the
arguments and measurements that support them, and its status, for later work on it.

## Plan and status

| Stage | Content | Status |
|---|---|---|
| Stage 1, Part 1 (`main`) | Feature-for-feature float64 port; traceable by `jit`/`vmap`/`grad`; GPU | Complete (2026-12-12, commit 75754f9; see Verification) |
| Stage 1, Part 2 (branch `f32`) | float32 version, thresholds and tolerances re-tuned against Stamnes' FORTRAN DISORT (single precision, via pyDISORT), and the float64 study | Explored 2026-12-13, then deferred by the user (see *Part 2 exploration*) |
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
- **Beam particular solutions** (since 2026-12-16, as PythonicDISORT 2.0.3): in the eigenbasis, by two N x N solves (with
  `eigenvecs_GpG` and `eigenvecs_GmG`), after moving every eigenvalue within `_RESONANCE_SHIFT` of 1/mu0 to exactly that
  far from it (1e-6 on `main`, 1e-3 on this branch: see *PythonicDISORT 2.0.3 and the float32 thresholds*); the
  isotropic source's `G^-1 (1/mu)` by one N x N solve. Until then: an LU solve, and a pseudo-inverse in the eigenbasis
  within 1e-12 of resonance.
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
  NumPy arrays: concrete evaluation points stay NumPy (`subroutines._atleast_1d`) for that reason.
- Gradients are kept finite where a branch is not taken (`where` with safe arguments): the no-scattering shortcut, the
  near-singular integrals of IotS and NT (`exprel`, Taylor series), square roots at 0 (`_safe_sqrt`) and powers of 0
  (`_int_powers`).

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
- **Gate D, GPU** (`JAX_throughput.py`, retrieval configuration, A100-SXM4-40GB, idle machine, 2026-12-12, before the
  optimizations below): forward 46 columns/s at batch 1, 260 at 8, 709 at 32, 847 at 64, 997 at 128, 1073 at 256
  (peak 30 GB); 7-column forward-mode Jacobians 32, 117, 154, 160 at 64 (peak 20 GB), out of memory from 128.
  PythonicDISORT: 0.25 s per forward.
- **Gate C, CPU** (12 threads, warm, solve and evaluation of the fluxes and of the intensity at 4 x 5 x 2 points):
  at the retrieval size (48 streams, 16 layers, 32 Fourier modes, NT, IotS) one compiled call takes 207 ms against
  PythonicDISORT's 241 ms, an eager call 220 ms (249 ms before the two compiled functions above); on test problem 8c
  (8 streams, 2 layers, IotS) a compiled call takes 0.31 ms, an eager call 16 ms, PythonicDISORT 2.2 ms.
  `pytest --jaxdisort-mode=bench` times every call of the suite, eager and compiled, against PythonicDISORT.
- **GPU profile** (2026-12-12; JAX profiler traces of the retrieval configuration, kernel times attributed to
  JAXDISORT's jitted functions; XLA cost and memory analyses). Method: `jax.profiler.trace` records the GPU kernels
  through CUPTI; in its `*.trace.json.gz`, each kernel event's `args.name` is the JAX name stack (e.g.
  `jit(toa)/vmap(jit(_coeffs_kernel))/while/...`) and `args.hlo_op` the HLO instruction. XLA's command buffers (CUDA
  graphs) hide these names unless `XLA_FLAGS=--xla_gpu_enable_command_buffer=` (8% slower, so for attribution only).
  `jax.jit(f).lower(...).compile()` gives `cost_analysis()` (flops and bytes, without the cuSOLVER and cuBLAS calls)
  and `memory_analysis()`; `XLA_FLAGS=--xla_dump_to=DIR --xla_dump_hlo_as_text` dumps the buffer assignment, whose
  largest values locate the memory peak. On the CPU the same trace holds one event per XLA thunk.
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
- **GPU scaling after these** (`JAX_throughput.py`, A100, forward / 7-column Jacobian in columns per second): 16 layers
  113 / 67 at batch 1, 1046 / 252 at 32, 1223 / 268 at 128 (23 GB), forward 1264 at 256; 32 layers 69 / 38, 568 / 129,
  forward 634 at 256; 64 layers 39 / 25, 295 / 65, forward 313 at 128. Throughput scales as 1 / NLayers and saturates
  from batch 32 to 128; memory grows with batch x NLayers. The remaining ceiling is cuSOLVER's and cuBLAS's batched
  small-matrix kernels (about half of the GPU time); float32 is Part 2.

## Custom GPU kernels (possible future work)

After the optimizations above, cuSOLVER's and cuBLAS's batched small-matrix kernels take about half of the GPU time
at the retrieval configuration (batch 256: Jacobi `eigh` on 24 x 24 blocks 49 ms, block Thomas's LU and triangular
solves on 48 x 48 blocks about 50 ms, of 192 ms), and layout transposes around these calls another 10%. The user has
experience with Triton and would consider writing kernels specialized for these, provided they are standalone and can
be swapped in and out. That is plausible.

**The problems** (N = NQuad/2 = 24; retrieval configuration at batch 256: 256 columns x 32 Fourier modes x 16 layers):

| Where | Problem, per instance | Instances | GPU time (batch 256) |
|---|---|---|---|
| `_gen_and_part_sols_kernel` (eigen step) | Cholesky `X_o = L L^T` (N x N); `M = L^T X_e L`; symmetric eigendecomposition of `M` (cuSOLVER Jacobi); `L^-T V` (triangular solve); the beam's particular solution, an N x N LU solve with one right-hand side | 131,072 independent (column, mode, layer) | `eigh` 49 ms; the rest about 15 ms |
| `_block_tridiagonal_eliminate`, `_forward`, `_back` (block Thomas) | For each layer in turn: LU with partial pivoting of the reduced 2N x 2N diagonal block; its solve with N + 1 right-hand sides (`Y`, `z`); the Schur update of the next block's upper half, `(A_upper Y) C_lower`; then back substitution up the layers | 8,192 independent (column, mode) systems, each a sequence of 16 dependent steps | about 74 ms (LU 32, triangular solves 21, the rest copies and updates) |

**Why they are "small" despite batching.** Batching multiplies the number of problems, not their size. Each matrix is
4.6 KB (24 x 24) or 18 KB (48 x 48) in float64, so it fits in one streaming multiprocessor's registers or shared
memory, and its O(n^3) work on O(n^2) data is about n/24 flop per byte (an LU read and written once): about
2 flop/byte for the 48 x 48 LU, below the A100's FP64 ridge point (about 6 flop/byte). The work is therefore bound by memory traffic unless a matrix stays
on chip from start to finish. The vendor routines instead run each stage as its own kernel, every one streaming the
whole batch through HBM: LU panels, pivots to permutation, the row permutation, two triangular solves; XLA adds the
Schur products, slices and layout transposes (row-major to the column-major the libraries expect). They are tuned
for larger matrices, and cuSOLVER's batched Jacobi (n <= 32) runs its sweeps in several launches. Block Thomas
compounds this: its layers form a sequential recurrence, so each of the 16 steps launches about 20 kernels. At batch
256 one layer's LU takes 1.9 ms against 0.2 ms to read and write its blocks once at full bandwidth. At batch 1 the
same launches run with little work each, and the GPU is mostly idle.

**What successful kernels would do.**
- Block Thomas, one kernel for all layers: one Triton program per (column, mode) system, or a few per program; a loop
  over the layers inside the kernel. Each layer loads its blocks once (2N x 2N padded to 64 x 64; Triton's tiles are
  powers of two), factors the reduced block on chip with partial pivoting as now (column arg-max and row swap by
  masked or one-hot operations), solves for `[last N columns of the identity, z]`, writes `Y`, `z` and the
  factorization, and applies the Schur update to the next block. The back substitution reloads `Y`, `z` and
  `C_lower` in a reverse loop. A second entry point does the forward and back substitutions alone, for the 7
  tangents at once, from the stored factorization. Bounds at batch 256 (estimates): about 4e10 flop (4 ms at the FP64
  peak) and about 11 GB of HBM traffic (7 ms), against 74 ms measured; at batch 1, one launch instead of about 330.
- Eigen step, one kernel per small problem (or several per program, 24 x 24 padded to 32 x 32): on chip, Cholesky,
  `M = L^T X_e L`, cyclic Jacobi sweeps (parallel round-robin rotations, about 8 sweeps to float64 convergence)
  accumulating `V`, then `L^-T V`; one read of `X_o` and `X_e`, one write of `K^2` and the eigenvectors. Bounds at
  batch 256 (estimates): about 1e11 flop (13 ms at the FP64 peak) and 1.8 GB (1.2 ms), against about 64 ms measured.
  Replacing only `eigh` is the smaller step.
- Both: the same inputs and outputs as the JAX functions they replace (layers first; batch axes flattened by the
  wrapper), so the `custom_jvp` rule and the tests are unchanged; float64, and float32 for Part 2 (check Triton's
  float64 support for `tl.dot`, or use broadcast-and-sum products). Accuracy at least as good as now: block Thomas
  passes `JAX_banded_solver_test.py`; the eigensolver matches cuSOLVER's Jacobi (residual 1.1e-14 of the norm) or
  better (LAPACK 1.4e-15). Acceptance: the eager, jit and vmap suites, `JAX_gpu_test.py`, and `JAX_throughput.py`
  against the JAX implementation.

**Integration.**
- **Routes** (JAX 0.12.1): Pallas with its Triton backend (`jax.experimental.pallas.triton`; installed;
  `pallas_call` supports `vmap`); `jax-triton` (kernels in Triton's own language; a separate install); or a kernel
  compiled outside JAX and called through XLA's FFI (`jax.ffi.ffi_call`, whose `vmap_method` handles batching).
- **Swap points**: the three block-Thomas functions above, and `eigh` (or the whole Cholesky route) in
  `_gen_and_part_sols_kernel`. The JAX implementation stays the reference, the CPU path and the default; a switch
  (user-toggleable) selects the kernels.
- **Derivatives**: block Thomas needs none for forward mode, since its `custom_jvp` rule calls the same three
  functions for the tangents; reverse mode needs their transposes (substitutions with the transposed factors) or a
  `custom_vjp`. A custom `eigh` needs the standard JVP rule (from its eigenpairs), about 10 lines; a kernel for the
  whole Cholesky route needs a rule for the whole map.
- **Expected gain** (an estimate, not measured): if the kernels came within a few times of the bounds above, 20 to 35%
  of the time at large batches (the remaining half is other work), and more at batch 1, where launches dominate.

## Part 2 preparation (float32 branch)

Starts on the user's go-ahead, in a later session. Plan: `~/.claude/plans/` (the Stage 1 plan, Part 2 section).

- **Branch** `f32` from `main` (75754f9 or later). x64 not enabled on import; `_DTYPE = jnp.float32`.
- **Thresholds to re-tune** (all in `subroutines.py`, float64 values): `_SHORTCUT_THRESHOLD` 1e-8,
  `_RESONANCE_SHIFT` 1e-6, `_IOTS_NEAR_SINGULAR` 0.01, `_IMS_TAYLOR_RADIUS` 1, `_MU_SNAP` 1e-8,
  `_FOURIER_ERROR_FLOOR` 1e-8, `_EXPREL_SERIES_CUTOFF` 0.1 and `_EXPREL_SERIES_ORDER` 10 (truncation below 1e-19 at
  the cutoff), `_OMEGA_WARNING` 1e-6. Starting values come from Stamnes' DISORT (single
  precision; via pyDISORT, see the plan); each departure from DISORT's is put to the user.
- **Test tolerances to re-tune**: the unified 1e-11 consistency and identity checks of the ported tests (11, IotS,
  NT, D, PS); the JAX tests (`JAX_reference_test.py` 1e-10 against PythonicDISORT; `JAX_autodiff_test.py` finite
  differences with step 1e-6 and tolerance 1e-6, dot-product test 1e-9; `JAX_gpu_test.py` 1e-7;
  `JAX_banded_solver_test.py` backward error within 10 epsilons, forward error 1e-10); `conftest.py`'s jit/vmap
  comparison (1e-11 relative, 1e-14 absolute). The comparisons with Stamnes' DISORT (1e-3/1e-2) stay.
- **Check first** (accuracy against the 1% intensity yardstick):
  - the Cholesky eigen route: Stamnes, Tsay & Nakajima (1988) found it less accurate than Stamnes-Swanson in single
    precision; DISORT itself solves its eigenproblem (`ASYMTX`) in double precision. Whether the eigen step stays
    float64 is the user's call;
  - block Thomas: near conservative scattering its mode-0 error reached about 1e4 machine epsilons in float64
    (1.1e-12); the same amplification gives about 6e-4 in float32. Measure it against DISORT; one step of iterative
    refinement or a pivoted block LU are the known fixes (user's call);
  - cuSOLVER's Jacobi eigensolver in float32 on the GPU (in float64 it made GPU radiances differ from the CPU's by
    up to 7e-10).
- **float64 study** (both branches): FP64:FP32 rates of the hardware (A100 against A40-class GPUs, from NVIDIA's
  datasheets); what x64 changes inside JAX; measured throughput and memory (`JAX_throughput.py`, GPU profiles as in
  *Verification*); float32 radiances and Jacobians against float64 at the retrieval configuration.
- **Process**: the user's code guidelines (`~/.claude/CLAUDE.md`, "How I want code written"); optimizations and
  precision trade-offs are listed with measured gains and output changes for the user to pick; ask when uncertain.

## Part 2 exploration (2026-12-13; deferred)

The user deferred the float32 version: of importance, since GPUs with fast double precision are rare and growing rarer,
but not immediately; Stage 2 builds on Part 1. This branch holds the candidate below. Scripts and results (npz, json):
`~/ext/f32study` (`SUMMARY.md`).

**Reference.** Stamnes' DISORT 4.0.99, single precision, built from pyDISORT (`~/ext/pyDISORT`; conda env
`~/.conda_envs/fdisort` with gfortran; importable from the venv through `~/ext/disort_so`; driver
`~/ext/disort_driver/fdisort.py`). It reproduces the cached Stamnes results. It solves its eigenproblems (`ASYMTX`) and
the particular solutions for the beam (`UPBEAM`) in double precision, the boundary-value problem (`SGBCO`/`SGBSL`) in
single precision.

**Plain float32 fails on the GPU**: at the retrieval configuration (16 columns) the TOA radiances are 3% to 33% off,
one column NaN. Two causes:
- TF32: JAX computes float32 matrix products in TensorFloat-32 on the A100 by default (about 1e-3).
- The eigenproblems: K^2 spans up to 11 orders of magnitude (mode 0 near omega = 1: 6.5e-7 to 1.7e5 at 48 streams). In
  float32, cuSOLVER's Jacobi method errs by 4e-3 in modes >= 1 (84 times the value of mode 0's smallest), QR by 15%
  (2e4 times); LAPACK on the CPU by 6e-6 (0.73 times). Reversing the order of the nodes makes all of them worse. Every
  mode needs double precision, not only mode 0.

**Candidate** (this branch): x64 off; `jax_explicit_x64_dtypes = "allow"` and `jax_default_matmul_precision = "highest"`
on import; `_gen_and_part_sols_kernel` in float64 (inputs and NumPy constants converted explicitly, outputs in
float32); `_process_tau` compares `tau` in float32.
- TOA radiances 3e-6 to 9e-5 relative to float64 (DISORT: 4e-6 to 4e-5; float32-rounded inputs alone: <= 8e-7);
  7-direction Jacobians 3e-5 to 3e-4 of each column's largest value, up to 2e-2 in weakly sensitive directions.
- Against PythonicDISORT, the 40 random configurations: <= 4e-5. The comparisons with Stamnes' DISORT (1-9, 15) pass.
- Block Thomas in float32: backward error <= 0.44 epsilon (sgbsv's: 6), forward error as LAPACK's sgbsv (mode 0
  <= 6e-5, modes >= 1 <= 1.1e-6); neither refinement nor a pivoted block LU is needed.
- Inherent limits, shared by the single-precision DISORT: near a resonance away from a node (an eigenvalue within about
  1e-4 of 1/mu0) the beam's particular solution cancels a homogeneous term (5e-4 in test I's configuration); near
  omega = 1, 1 - omega has few digits (6% at 1 - omega = 1e-6): radiances are unaffected, but the derivatives with
  respect to omega differ by 1.4e-2 between GPU and CPU at omega = 0.99999.

**Speed** (A100, retrieval configuration, columns/s, forward / 7-direction Jacobian), float64 -> candidate: 16 layers,
batch 1: 115 / 67 -> 127 / 71; batch 32: 865 / 253 -> 1048 / 306; batch 128: 1223 / 268 -> 1516 / 323 (Jacobian peak
23.4 -> 17.6 GB). 32 and 64 layers: +17% to +36% at batch >= 32, +3% to +10% at batch 1. GPU time at batch 256: float64
202 ms (eigenproblems 85, block Thomas 82), candidate 163 ms (eigenproblems, float64, 86, i.e. 53%; block Thomas 55):
the float64 eigen step caps the gain (pure float32, inaccurate: +53% / +67%). "highest" costs 2% to 4%. CPU (12
threads): -4% to -21% time. Hardware (datasheets): A100 FP64 9.7 TFLOPS, FP32 19.5 (1:2); A40 FP32 37.4, FP64 about
0.58 (1:64, a third-party figure).

**To finish, when resumed.**
- Thresholds: done (2026-12-16; *PythonicDISORT 2.0.3 and the float32 thresholds*). `_RESONANCE_SHIFT` 1e-6 -> 1e-3 and
  `_FOURIER_ERROR_FLOOR` 1e-8 -> 1e-6 (the noise floor of DISORT's `disotest`); the others keep their float64 values
  (the float64 eigen step keeps `_SHORTCUT_THRESHOLD` meaningful).
- Test tolerances (largest measured error): identity checks 1e-11 -> 1e-4 (2.3e-5); finite-difference checks with step
  1e-3, tolerance 1e-2 (4.5e-4); antiderivative references by a 256-point Gauss-Legendre rule per layer, since
  `quad_vec` cannot converge on float32 integrands, and "just inside a layer" taken in float32 (1.3e-5); against
  PythonicDISORT 1e-10 -> 1e-4 (4e-5); dot-product test 2.5e-7. Float32 artifacts of the tests: `exprel` arguments
  beyond float32's exponent range, the radii of the plane-parallel limit, exact comparisons with float64 constants,
  finite differences of the retrieval configuration that step omega past 1. The jit and vmap modes were not run.
- Decision pending: the two process-wide JAX settings, or the same scoped to JAXDISORT's functions.

**TMS beyond NFourier and the Fourier error** (2026-12-15, from `main`; the fixes of PythonicDISORT 2.0.2). With
`NFourier < NLeg`, the TMS correction subtracted the single scattering by the delta-M phase function in every Fourier
mode, while `u_star` holds only the first `NFourier`, so the modes from `NFourier` on were lost; and with the NT
corrections the Fourier error reported the whole last mode, whose delta-M single scattering the corrections replace.
- `_NT_corrections` precomputes the delta-M single scattering of modes `NFourier - 1` to `NLeg - 1` at -mu0
  (`TMS_mode_coeffs`); the kernel adds modes `NFourier` on to `mathscr_B_series` and, when the error is requested,
  appends mode `NFourier - 1` without its cosine as one more `phi` column, which goes through the TMS correction and
  its `tau`-derivative and antiderivative (the IMS correction acts on the first `Nphi` columns only). The intensity
  functions (nodal and IotS) move their bodies into `_u_with_last_mode`, attached to `u`; `u_corrected` returns
  `_Fourier_error(last mode - that column, its cosines, corrected intensity)`. Without the NT corrections, or where
  they do not apply, nothing changes.
- Checks: at `NFourier = NLeg` the intensity was unchanged (1.4e-14 against PythonicDISORT 2.0.1); `NT_test.py`'s
  `test_NT_beyond_NFourier` (32 streams, 12 modes: 4.1e-4 of the largest intensity at the nodes and 4.4e-4 by IotS
  from all modes, against 3.6e-2 and 4.9e-3 when every mode is subtracted) and `test_NT_Fourier_error` (the error equals
  the relative change of the intensity from solving the last mode, at the nodes and by IotS, every
  `tau_derivative_order`).
  Against branch `retrieval`'s `toa_reflectance`, which instead leaves the beam's single scattering out of the source
  function and lets the TMS term carry all of it, the top-of-atmosphere reflectances agree to 3.1e-13 (Mie optics,
  48 streams with 16 and 32 modes, 64 with 24 and 64).
- PythonicDISORT 2.0.2 made the same two fixes, with the same structure (`TMS_mode_coeffs`, the extra `phi` column,
  `_with_last_mode`), so `JAX_reference_test.py` again compares every output with it.
- On this branch, in float32 (same configuration as `test_NT_beyond_NFourier`, 32 streams, 12 modes): 3.7e-4 from all
  modes at the nodes, as in float64 (every mode subtracted: 3.1e-2); with all 32 modes, 3.0e-6 from PythonicDISORT. The
  Fourier error equals the change from solving the last mode to 3 or 4 digits at 12 modes; at 32 modes the change is
  float32 rounding (1e-7) against an error of 1e-10 or less, so `test_NT_Fourier_error`, like the other identity checks
  here, needs float32 tolerances (*Test tolerances to re-tune*).

**Resonance threshold 1e-8 -> 1e-12** (user's decision 2026-12-15). Within the threshold a (mode, layer) pair drops the
resonant eigen-direction of the beam's particular solution, which is wrong by a finite amount; outside it the regular
solve loses accuracy only as the eigenvalue nears 1/mu0. Scan (branch `retrieval`, `toa_reflectance`, Mie optics at
0.55 um, 5 layers, 64 streams, 32 modes, mu0 = (1 + eta) / K for an eigenvalue K = 1.2197 of mode 2 in the third
layer), relative to the largest reflectance, against a smooth fit through |eta| in [1e-4, 1e-2]: the regular solve errs
by about 6e-19 / |K - 1/mu0| (4.9e-9 at |eta| 1e-10, 5.0e-7 at 1e-12, 5e-5 at 1e-14; 4e-10 at most, the fit's own error,
from 1e-8 up), the pseudo-inverse by 9.8e-4 at every |eta| within the threshold. In a retrieval (64 streams, profile
105, 128 layers) such a band, about 4.5e-5 wide in ln r_base, shifted the radiances by 0.023 noise units, enough to
trip the layering check; with 1e-12 it is gone. Exact resonances (mu0 at a quadrature node, in the modes that barely
scatter) still take the pseudo-inverse.
With 1e-12, mu0 at a quadrature node: `JAX_reference_test.py`'s resonance case agrees with PythonicDISORT 2.0.2 to
5.1e-14 in the intensity and 2.7e-15 in the upward flux (1.3e-12 against 2.0.1 at 1e-8); `JAX_toa_test.py`'s, 3.1e-15.

**PythonicDISORT 2.0.3** (2026-12-16, from `main`). 2.0.3 solves the beam's particular solution in the eigenbasis, `B = -G (1/mu0 +
K)^-1 G^-1 X` in N x N blocks (two solves with `eigenvecs_GpG` and `eigenvecs_GmG`, two products), after moving every
eigenvalue within 1e-6 of 1/mu0 to exactly 1e-6 from it, in `K_collect` as well; computes the isotropic source's
`G^-1 (1/mu)` by one N x N solve instead of inverting G; makes complex eigenpairs NaN (with a warning) instead of
keeping their real parts; and drops the warnings on near resonance, `NFourier > 64`, Legendre coefficients beyond 0.95
and snapped `mu`. JAXDISORT follows (`_RESONANCE_SHIFT` replaces `_RESONANCE_THRESHOLD`; `_LEG_COEFF_WARNING` and the
unused `M_inv` argument of `_assemble_intensity_and_fluxes` are gone). Pairs whose odd part is not positive definite,
the Cholesky route's counterpart of complex eigenpairs, were already NaN with their own warning.
- On `main`: speed (`JAX_throughput.py`, CPU, 12 threads, batch 16, four runs each, against the code before): forward -1%,
  7-direction Jacobian -7%. Rejected: the inverses of `eigenvecs_GmG` and `eigenvecs_GpG` in closed form from the
  Cholesky route (`diag(2 norms) V^T L^T diag(t)`, `-diag(2 norms K) V^T L^-1 diag(t)`, since `amb Q = -diag(1/t) L V`),
  -3.5% forward but +5.5% Jacobian.
- Checks on `main`: the whole suite passes against 2.0.3 (142 passed, the 3 GPU tests skipped), the 40 random configurations to
  1e-10. The resonance case (mu0 at a node; 4 eigenvalues moved, in modes 9 to 12 of the third layer) agrees to 1.6e-14
  in the intensity and 1.3e-15 in the upward flux, now within the 1e-10 of the other comparisons (1e-6 before).
- The scan of *Resonance threshold 1e-8 -> 1e-12* (branch `retrieval`), repeated: at every |eta| from 0 to 1e-2 the
  error stays at the fit's own, at most 3.6e-10 (pseudo-inverse within its threshold: 9.8e-4; regular solve at |eta|
  1e-14: 5e-5). Moving an eigenvalue by 1e-6 costs at most 3.7e-8 of the largest intensity in test I's configuration
  and 2.8e-10 with Mie optics at 48 streams (scans below).
  This supersedes the decision of 2026-12-15.

**PythonicDISORT 2.0.3 and the float32 thresholds** (2026-12-16; the user asked for the thresholds to be re-tuned). The
particular solution is computed in float64 but used in float32 by the boundary-value solve and the evaluation, where
near a resonance its large near-resonant component cancels a homogeneous term: the float32 error grows like c / delta
(delta = |K - 1/mu0|), while moving K by `_RESONANCE_SHIFT` costs about a x shift. Scans (`~/ext/f32study/resonance_shift`):
float32 inputs for both, mu0 = 1/(K0 - delta) with delta from 1e-2 down to float32's resolution (about 5e-8), the
reference `main` with a 1e-9 shift; the largest error over the scan, relative to the largest intensity:

| `_RESONANCE_SHIFT` | none | 1e-6 | 1e-5 | 1e-4 | 3e-4 | 1e-3 | 3e-3 | away from resonance |
|---|---|---|---|---|---|---|---|---|
| Test I's configuration (16 streams; mode-9 eigenvalue nearest 1/0.6) | 0.72 | 2.9e-2 | 1.3e-3 | 4.6e-4 | 2.3e-4 | 4.5e-5 | 1.2e-4 | 2.1e-5 |
| Mie, 0.55 um, 48 streams, 32 modes (a mode-2 eigenvalue of the third layer) | 5.9e-4 | 8.8e-5 | 8.8e-5 | 8.8e-5 | | 8.8e-5 | | 6.7e-5 |

In test I's configuration c is about 3.5e-8 and a about 0.036 (float64: 3.7e-8 at 1e-6, 3.6e-5 at 1e-3), so the best
shift, sqrt(c / a), is about 1e-3; the Mie case is far from both limits. `_RESONANCE_SHIFT` = 1e-3. Stamnes' DISORT
(single precision) instead uses 0.999 mu0 in the particular solution where |1 - mu0^2 K^2| < 1.2e-5, so between about
1e-5 and 1e-3 its errors are the c / delta ones (*Part 2 exploration*: 5e-4 in test I at delta = 3.7e-5). With 1e-3,
against PythonicDISORT 2.0.3: the 40 random configurations of `JAX_reference_test.py` agree to 4.0e-5 (as before), its
resonance case (mu0 at a node) to 8.0e-6. `_FOURIER_ERROR_FLOOR` 1e-8 -> 1e-6 as the exploration recommended (not
measured again); the other thresholds keep their float64 values. The tests keep their float64 tolerances.
