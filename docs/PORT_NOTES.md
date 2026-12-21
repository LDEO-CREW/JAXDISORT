# JAXDISORT port notes

JAXDISORT is a JAX port of PythonicDISORT. It started from version 2.0.1, has been updated to 2.0.3 and is tested
against it. This file records the decisions behind the port, the measurements that support them, and its status.

## Plan and status

| Stage | Content | Status |
|---|---|---|
| Stage 1, Part 1 (`main`) | Feature-for-feature float64 port; traceable by `jit`/`vmap`/`grad`; GPU | Complete (2026-12-12, commit 75754f9; see Verification) |
| Stage 1, Part 2 (branch `f32`) | float32 version, thresholds and tolerances re-tuned against Stamnes' FORTRAN DISORT (single precision, via pyDISORT), and the float64 study | Explored 2026-12-13, then deferred by the user (see *Part 2 exploration*) |
| Stage 2 (branch `retrieval`) | The retrieval machinery, on `jaxdisort` (rebuilt on `main` 2026-12-21) | Complete (2026-12-16; rebuilt 2026-12-21); see the branch's `docs/PORT_NOTES.md`, *Stage 2*, and `docs/RETRIEVAL.md` |

## Decisions (2026-12-12)

- **Eigenproblem**: Cholesky + `eigh` (Stamnes, Tsay & Nakajima 1988, JQSRT 39, 415) instead of the nonsymmetric `eig`:
  with `t = sqrt(W mu)`, `X_o = -diag(t) amb diag(1/t)` and `X_e = -diag(t) apb diag(1/t)` are symmetric,
  `X_o = L L^T`, and `eigh(L^T X_e L)` gives `K^2` and `V`; the eigenvectors of `apb @ amb` are `diag(1/t) L^-T V`.
  `X_o` (the odd-parity part, with no l = 0 term) stays positive definite even at omega = 1: smallest margin 0.174
  over the test-suite configurations and 0.124 over the production cloud optics, where a margin of 0 would break the
  Cholesky decomposition. The paper found the route less accurate than Stamnes-Swanson only in single precision;
  JAXDISORT uses it for its real, supported `eigh` derivative.
- **Banded boundary-condition solve** (NLayers >= `use_banded_solver_NLayers`): plain block Thomas, see below.
- **Beam particular solutions** (as PythonicDISORT 2.0.3): in the eigenbasis, by two N x N solves (with
  `eigenvecs_GpG` and `eigenvecs_GmG`), after moving every eigenvalue within `_RESONANCE_SHIFT` of 1/mu0 to exactly that
  far from it (1e-6 on `main`, 1e-3 on this branch: see *The float32 thresholds*); the isotropic source's
  `G^-1 (1/mu)` by one N x N solve.
- **Precision**: `jax_enable_x64` is set on import (Part 1 is float64 only; this branch: *Part 2 exploration*).
- **Names**: package `JAXDISORT`, solver `jaxdisort`, alias `pydisort`.
- **Caches**: the `cache_asso_leg` argument and its table cache are removed, and so is the cache of the associated
  Legendre recurrence coefficients (they are only computed while tracing); PythonicDISORT's caches of the
  Gauss-Legendre nodes (about 0.2 ms per call) and of the Fourier weights of BC and BDRF functions are kept.
- **Goal: GPUs** (user, 2026-12-12): JAXDISORT is to show excellent GPU acceleration and scaling (`jit` + `vmap` over
  columns, wavelengths and Jacobian tangents). CPU speed matters less: PythonicDISORT and Stamnes' DISORT are only a
  CPU baseline, a sense of how much optimization to push for.
- **Speed is judged on one compiled call** (solve and evaluation under one `jax.jit`). A warm eager call does not
  retrace, but pays JAX's dispatch: 13 to 40 us per call of a compiled function and 25 to 120 us per `jax.numpy`
  operation outside one, against 1 to 3 us per NumPy operation.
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
are kept per tangent.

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
    to its largest value; XLA fuses the traced computation differently, which changes rounding: up to 3e-12 seen).
  - `JAX_autodiff_test.py`: forward mode against central finite differences agrees to 2e-10 to 8e-10 relative (4.5e-8
    for the 48-stream configuration below; bound 1e-6); reverse mode against forward mode (dot-product test) to about
    1e-16, except 3.6e-11 for that configuration, whose mode 0 is ill-conditioned (bound 1e-9); `jacfwd` against
    `jacrev` and finite differences column by column; derivatives with respect to tau, phi and mu; the autodiff
    tau-derivative equals the analytic one (`tau_derivative_order = 1`).
  - Compiled kernels accumulate: the whole suite in one process exhausted `vm.max_map_count` (65530 memory mappings)
    and aborted, so `conftest.py` frees them after each test (`jax.clear_caches()`). A long-running process which
    compiles many distinct configurations needs the same.
- **Reference equivalence** (`JAX_reference_test.py`): 40 random configurations over every feature combination agree
  with PythonicDISORT 2.0.3 to 1e-10 relative in every output (all `tau_derivative_order`s, at the quadrature nodes and
  by IotS, actinic fluxes, Fourier errors), and so does the resonant case (mu0 at a quadrature node: 1.6e-14 in the
  intensity).
- **GPU eigensolver** (A100-SXM4-40GB): JAX's default for small batched matrices on GPUs is cuSOLVER's Jacobi method
  (residual 1.1e-14 of the norm, against 1.4e-15 for LAPACK). On the configuration below (omega up to 0.99999) the GPU
  radiances differ from the CPU's (which match PythonicDISORT to 3e-14) by up to 7e-10 relative; the QR eigensolver
  would bring them to 9e-12 at 3% (Jacobians) to 16% (forward) of the throughput. The user kept the default as long as
  intensities stay accurate to 1% (2026-12-12); `JAX_gpu_test.py` bounds GPU against CPU by 1e-7, about the accuracy of
  Stamnes' single-precision DISORT.

## Performance

Configuration (`pydisotest/JAX_throughput.py` unless stated): 48 streams, 16 layers, 32 Fourier modes, NT corrections,
radiances by IotS; Jacobians are forward mode with 7 tangents.

- **GPU** (A100-SXM4-40GB): columns per second, forward / Jacobian, against the batch (columns per call); "-": out of
  the GPU's 40 GB.

  | Layers | batch 1 | batch 8 | batch 32 | batch 128 | batch 256 |
  |---|---|---|---|---|---|
  | 16 | 113 / 67 | 527 / 174 | 1046 / 252 | 1223 / 268 (Jacobian 23 GB) | 1264 / - |
  | 32 | 69 / 38 | 289 / 106 | 568 / 129 | 617 / - | 634 / - |
  | 64 | 39 / 25 | 193 / 55 | 295 / 65 | 313 / - | - / - |

  Throughput scales as 1 / NLayers and saturates from batch 32 to 128; memory grows with batch x NLayers.
  PythonicDISORT: 0.25 s per forward.
- **CPU against PythonicDISORT** (Gate C, 12 threads, warm, solve and evaluation of the fluxes and of the intensity at
  4 x 5 x 2 points): one compiled call takes 207 ms against PythonicDISORT's 241 ms, an eager call 220 ms; on test
  problem 8c (8 streams, 2 layers, IotS) a compiled call takes 0.31 ms, an eager call 16 ms, PythonicDISORT 2.2 ms.
  `pytest --jaxdisort-mode=bench` times every call of the suite, eager and compiled, against PythonicDISORT.
- **CPU, one column per core** (2026-12-13; a 6-core VM, 2 hyperthreads per core; scripts outside the repository,
  `~/ext/cpu_scaling`): one column on one core takes 0.173 s (forward; 0.23 s with 12 threads in one process), 1.09 s
  (Jacobian) and 0.8 ms (fluxes only, 22 streams, 10 layers; 0.5 ms in batches of 8 or more, whereas a batch of 8 slows
  the radiance forward by 9%). With one pinned process per core, each keeps 97% to 101% of its speed alone with 2 or 3
  processes and 92% to 99% with 6; hyperthreads add 11% to 21% in all. Compiling on one core takes 9.7 s (forward),
  19.4 s (Jacobian) and 5.3 s (fluxes), loading from the persistent compilation cache 0.07 to 0.33 s; a process with one
  function starts in 3 to 5 s and holds 0.6 GB (forward, fluxes) or 1.1 GB (Jacobian). One A100 at batch 128 does the
  work of about 225 cores (forward) or 315 (Jacobian).
- **What works on CPUs**: pin each process to one hardware thread (`taskset -c`); XLA and OpenBLAS (which runs JAX's
  LAPACK calls) size their thread pools to the CPU affinity, so the process runs single-threaded. Unpinned processes
  must at least set `OPENBLAS_NUM_THREADS=1`: OpenBLAS's threads spin on every CPU, and 6 unpinned processes made almost
  no progress without it. `--xla_cpu_multi_thread_eigen=false` changes nothing measurable.
- **GPU profile** (2026-12-12; `jax.profiler.trace`, whose CUPTI kernel events carry the JAX name stack unless XLA's
  CUDA graphs hide it, `XLA_FLAGS=--xla_gpu_enable_command_buffer=`; `cost_analysis()` and `memory_analysis()` of the
  compiled call). Before the optimizations kept on 2026-12-12:
  - One column (22 ms) was bound by kernel launches: 3954 kernels and 4905 device copies per call, the GPU busy less
    than half the time; the 1536-step Legendre recurrence of the NT corrections alone was 3087 kernels and 5 ms.
  - At batch 256 (240 ms, GPU 94% busy) batched small dense linear algebra dominated: block Thomas's LU and triangular
    solves on 48 x 48 blocks 38%, cuSOLVER's Jacobi `eigh` on 24 x 24 blocks 23%, layout transposes about 10%. Roofline
    (XLA's count, which omits the cuSOLVER and cuBLAS calls): 0.55 flop/byte, 0.19 TFLOP/s (2% of the FP64 peak) and
    345 GB/s (22% of the HBM bandwidth): small-matrix kernels, not compute, bound the throughput.
  - A Jacobian at batch 64 (20 GB of temporaries) was mostly block Thomas's forward-mode tangents: the elimination
    factors of every layer, mode and column for each of the 7 tangents.
- **Jacobian profile** (2026-12-13; A100 at batch 128 and one CPU core). From forward to Jacobian, on the GPU and on the
  CPU: the eigen step 44 to 259 ms and 76 to 414 ms (on the CPU most of another 266 ms outside the named kernels are
  tangents of its 24 x 24 matrices); block Thomas 48 to 115 ms and 60 to 196 ms; IotS 5 to 57 ms and 12 to 212 ms. Pure
  data movement takes the same share of both (GPU 10%, CPU about 20%). A JVP rule for the whole eigen step is deferred
  until custom GPU kernels are examined (user, 2026-12-13): its tangents spend 57 ms of the GPU's 259 in four triangular
  solves (JAX's rules for `cholesky` and `triangular_solve`) against 25 ms for `eigh`, and the eigenvector matrix
  `diag(1/t) L^-T V` has the closed-form inverse `V^T L^T diag(t)`, which would turn those solves into matrix products.

## Custom GPU kernels (possible future work)

cuSOLVER's and cuBLAS's batched small-matrix kernels take about half of the GPU time at the configuration above
(batch 256: about 100 ms of 192), and layout transposes around these calls another 10%. The user would consider
writing Triton kernels specialized for these, provided they are standalone and can be swapped in and out.

**The problems** (N = NQuad/2 = 24; batch 256: 256 columns x 32 Fourier modes x 16 layers):

| Where | Problem, per instance | Instances | GPU time (batch 256) |
|---|---|---|---|
| `_gen_and_part_sols_kernel` (eigen step) | Cholesky `X_o = L L^T` (N x N); `M = L^T X_e L`; symmetric eigendecomposition of `M` (cuSOLVER Jacobi); `L^-T V` (triangular solve); the beam's particular solution, two N x N solves | 131,072 independent (column, mode, layer) | `eigh` 49 ms; the rest about 15 ms |
| `_block_tridiagonal_eliminate`, `_forward`, `_back` (block Thomas) | For each layer in turn: LU with partial pivoting of the reduced 2N x 2N diagonal block; its solve with N + 1 right-hand sides (`Y`, `z`); the Schur update of the next block's upper half, `(A_upper Y) C_lower`; then back substitution up the layers | 8,192 independent (column, mode) systems, each a sequence of 16 dependent steps | about 74 ms (LU 32, triangular solves 21, the rest copies and updates) |

**Why they are "small" despite batching.** Batching multiplies the number of problems, not their size. Each matrix is
4.6 KB (24 x 24) or 18 KB (48 x 48) in float64, so it fits in one streaming multiprocessor's registers or shared
memory, and its O(n^3) work on O(n^2) data is about n/24 flop per byte (an LU read and written once): about 2
flop/byte for the 48 x 48 LU, below the A100's FP64 ridge point (about 6 flop/byte). The work is therefore bound by
memory traffic unless a matrix stays on chip from start to finish. The vendor routines instead run each stage as its
own kernel, every one streaming the whole batch through HBM: LU panels, pivots to permutation, the row permutation, two
triangular solves; XLA adds the Schur products, slices and layout transposes (row-major to the column-major the
libraries expect). They are tuned for larger matrices, and cuSOLVER's batched Jacobi (n <= 32) runs its sweeps in
several launches. Block Thomas compounds this: its layers form a sequential recurrence, so each of the 16 steps
launches about 20 kernels. At batch 256 one layer's LU takes 1.9 ms against 0.2 ms to read and write its blocks once
at full bandwidth. At batch 1 the same launches run with little work each, and the GPU is mostly idle.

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

## Part 2 exploration (2026-12-13; deferred)

The user deferred the float32 version: of importance, since GPUs with fast double precision are rare and growing rarer,
but not immediately; Stage 2 builds on Part 1. This branch holds the candidate below. Scripts and results (npz, json):
`~/ext/f32study` (`SUMMARY.md`).

**Reference.** Stamnes' DISORT 4.0.99, single precision, built from pyDISORT (`~/ext/pyDISORT`; conda env
`~/.conda_envs/fdisort` with gfortran; importable from the venv through `~/ext/disort_so`; driver
`~/ext/disort_driver/fdisort.py`). It reproduces the cached Stamnes results. It solves its eigenproblems (`ASYMTX`) and
the particular solutions for the beam (`UPBEAM`) in double precision, the boundary-value problem (`SGBCO`/`SGBSL`) in
single precision.

**Plain float32 fails on the GPU**: at the configuration of *Performance* (16 columns) the TOA radiances are 3% to 33%
off, one column NaN. Two causes:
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

**Speed** (A100, the configuration of *Performance*, columns/s, forward / 7-direction Jacobian), float64 -> candidate:
16 layers, batch 1: 115 / 67 -> 127 / 71; batch 32: 865 / 253 -> 1048 / 306; batch 128: 1223 / 268 -> 1516 / 323
(Jacobian peak 23.4 -> 17.6 GB). 32 and 64 layers: +17% to +36% at batch >= 32, +3% to +10% at batch 1. GPU time at
batch 256: float64 202 ms (eigenproblems 85, block Thomas 82), candidate 163 ms (eigenproblems, float64, 86, i.e. 53%;
block Thomas 55): the float64 eigen step caps the gain (pure float32, inaccurate: +53% / +67%). "highest" costs 2% to
4%. CPU (12 threads): -4% to -21% time. Hardware (datasheets): A100 FP64 9.7 TFLOPS, FP32 19.5 (1:2); A40 FP32 37.4,
FP64 about 0.58 (1:64, a third-party figure).

**To finish, when resumed.**
- Thresholds: done (2026-12-16; *The float32 thresholds*). `_RESONANCE_SHIFT` 1e-6 -> 1e-3 and
  `_FOURIER_ERROR_FLOOR` 1e-8 -> 1e-6 (the noise floor of DISORT's `disotest`); the others keep their float64 values
  (the float64 eigen step keeps `_SHORTCUT_THRESHOLD` meaningful).
- Test tolerances (largest measured error): identity checks 1e-11 -> 1e-4 (2.3e-5); finite-difference checks with step
  1e-3, tolerance 1e-2 (4.5e-4); antiderivative references by a 256-point Gauss-Legendre rule per layer, since
  `quad_vec` cannot converge on float32 integrands, and "just inside a layer" taken in float32 (1.3e-5); against
  PythonicDISORT 1e-10 -> 1e-4 (4e-5); dot-product test 2.5e-7. Float32 artifacts of the tests: `exprel` arguments
  beyond float32's exponent range, the radii of the plane-parallel limit, exact comparisons with float64 constants,
  finite differences of the retrieval configuration that step omega past 1. The jit and vmap modes were not run.
- Decision pending: the two process-wide JAX settings, or the same scoped to JAXDISORT's functions.

**The float32 thresholds** (2026-12-16; the user asked for the thresholds to be re-tuned). The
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
