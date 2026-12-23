# JAXDISORT port notes

JAXDISORT is a JAX port of PythonicDISORT. It started from version 2.0.1, has been updated to 2.0.3 and is tested
against it. This file records the decisions behind the port, the measurements that support them, and its status.

## Plan and status

| Stage | Content | Status |
|---|---|---|
| Stage 1, Part 1 (`main`) | Feature-for-feature float64 port; traceable by `jit`/`vmap`/`grad`; GPU | Complete (2026-12-12, commit 75754f9; see Verification) |
| Stage 1, Part 2 (branch `f32`) | float32 version, thresholds and tolerances re-tuned against Stamnes' FORTRAN DISORT (single precision, via pyDISORT), and the float64 study | Explored 2026-12-13, then deferred by the user (see *Part 2*) |
| Stage 2 (branch `retrieval`) | The retrieval machinery, on `jaxdisort` (rebuilt on `main` 2026-12-21) | Complete (2026-12-16; rebuilt 2026-12-21); see *Stage 2* and `docs/RETRIEVAL.md` |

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
  `eigenvecs_GpG` and `eigenvecs_GmG`), after moving every eigenvalue within 1e-6 (`_RESONANCE_SHIFT`) of 1/mu0 to
  exactly 1e-6 from it; the isotropic source's `G^-1 (1/mu)` by one N x N solve.
- **Precision**: `jax_enable_x64` is set on import (Part 1 is float64 only).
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

## Part 2 (float32, branch `f32`)

**Deferred** (user, 2026-12-13): of importance, since GPUs with fast double precision are rare and growing rarer, but
not immediately. The exploration (branch `f32`, its `docs/PORT_NOTES.md`, *Part 2 exploration*; scripts and results
in `~/ext/f32study`), against Stamnes' DISORT 4.0.99 in single precision (which solves its eigenproblems in double):
- **Plain float32 fails on the GPU**, by 3% to 33% in the top-of-atmosphere radiances. JAX computes float32 matrix
  products in TensorFloat-32 on the A100 by default (about 1e-3), and float32 eigenproblems are wrong in every Fourier
  mode: K^2 spans up to 11 orders of magnitude, and cuSOLVER's float32 Jacobi method errs by 4e-3 in modes >= 1 (QR by
  15%, LAPACK on the CPU by 6e-6).
- **What works**: the eigen step in float64 (`jax_explicit_x64_dtypes = "allow"`), everything else in float32, matrix
  products at `"highest"` precision. Radiances agree with float64 to 3e-6 to 9e-5 (DISORT in single precision: 4e-6 to
  4e-5); Jacobians to 3e-5 to 3e-4 of each column's largest value. Block Thomas needs neither refinement nor pivoting in
  float32 (forward errors as LAPACK's `sgbsv`). Re-tuned thresholds: `_RESONANCE_SHIFT` 1e-3, `_FOURIER_ERROR_FLOOR`
  1e-6.
- **The float64 study**: the A100 gains 20% to 36% at batches of 32 or more (3% to 10% at batch 1), the float64 eigen
  step then taking half of the GPU time (pure float32, inaccurate, would gain 53% to 67%); the CPU 4% to 21%. The
  hardware decides the stakes: the A100 runs FP64 at half its FP32 rate (9.7 against 19.5 TFLOPS), the A40 at about
  1/64 (0.58 against 37.4).
- **When resumed**: the test tolerances (measured, listed on the branch) and whether the two process-wide JAX settings
  above are scoped to JAXDISORT's functions.
## Stage 2 (branch `retrieval`)

The branch is `main` and the retrieval pipeline built on `jaxdisort`; it replaces earlier retrieval code, and fixes to
the solver reach it by merging `main`. Stage 2 builds, tests and tunes the pipeline. The method is in
`docs/RETRIEVAL.md`, the analysis of layering and stream errors in `docs/LAYERING_AND_STREAMS.md`. Study scripts and
data live outside the repository, in the workspace's `stage2_runs/`.

**Decisions** (user, 2026-12-14 to 2026-12-22; the evidence is in the sections named):
- The retrieval runs on `main`'s `jaxdisort`, not on a pruned copy of it (*Forward*).
- Adaptive layering is purely an optimization of the interpolating layers between the fixed knots and must earn its
  keep against fixed layering in a comprehensive study. Adopted: per-run tiers, in steps of ×1.5, and the corrected
  forward with 16 streams and k = 2. Not adopted: SHDOMPP-style splitting, Richardson pairs, the correction's stream
  count chosen per case (*Layering*).
- ε = 0.1 posterior σ (*Layering*).
- Node selection is the hybrid rule: the residual test decides whether to add nodes, greedy decides where. Its
  answers with noise do not differ significantly from greedy's alone; it zigzags less (`RETRIEVAL.md`, Node
  selection). The test stays as it is, liberal by design.
- The candidate pool is settled: candidates every half resolution width from the top, down to a step above the veiled
  core's interface at transport depth 1; below it fixed knots, the interface and one per width, added after greedy,
  which starts from the top (`RETRIEVAL.md`, Node selection).
- The prior stays the climatology (uninformative would only mean a larger uncertainty), with correlation length two
  resolution widths, the longest that costs no resolved structure, as the default (user, 2026-12-23). Natural
  variability (ℓ = 4 in s) is the variant for a population that is trusted (`RETRIEVAL.md`, Prior).
- Greedy's gain threshold is 0.5, without a cap on the nodes (`RETRIEVAL.md`, Node selection; user, 2026-12-23).
- The full campaigns assume the truth's v_e and leave the v_e error term out; a truth at another v_e, and the term, are a
  separate, labelled experiment (user, 2026-12-23): `OSSE_VEFF=0.037` (the truths) with
  `RETRIEVAL_OPTICS_CACHE=<the 0.029 table>`, and for the term `VE_ERROR_TABLE=<the 0.046 table>` and
  `VE_ERROR_SIGMA=0.017`.
- The curvature penalty is ported in its adiabat-neutral form only, disabled (λ = 0).
- No re-meshing (*Re-meshing*).
- The LM runs per profile on the host; the forward evaluations of a campaign are batched on the GPU (`RETRIEVAL.md`,
  section Campaigns). Full campaigns, and re-solves of many answers, run this way (user, 2026-12-23): it is about 28
  times faster than a process per profile on 16 hardware threads (*Campaigns*).
- 64 streams and 32 Fourier modes; 32 views generated outside 5° of backscatter (glory geometries are operationally
  rare), and 8 more in their gaps for the truths (*Streams, Fourier modes and views*).
- "Operationally sufficient" accuracy is, for now, a retrieval bias of at most about 0.3 posterior σ under the
  instrument-only noise model; judging it against an operational S_ε with forward-model terms is a TODO.
- The instrument-only noise model (2 % per band, 0.5 % independent) stays the baseline; forward-model error terms (3D
  effects, inhomogeneity, gases, streams) would be a separate, labelled experiment.
- Truth radiances are the most accurate computable, converged in layers and streams with the phase function resolved,
  so that their accuracy is not an issue (*Truth radiances*).

**Forward** (2026-12-21). `retrieval_oe.RetrievalForward` evaluates `jaxdisort` (`f_arr`, `NT_cor=True`,
`BDRF=[albedo]`, `interpolate_mu=True`) at τ = 0 along the views. From 2026-12-14 the branch had run a copy of the
solver pruned to these outputs, with geometry tables precomputed in NumPy (`toa.py`, since deleted),
equal to `jaxdisort` to 2e-13 (`stage2_runs/proto/toa_vs_main`):

| | pruned | `jaxdisort` |
|---|---|---|
| one CPU core, 64 streams, 32 modes, 32 views, 1 band; 16 / 32 layers: forward | 0.300 / 0.611 s | 0.312 / 0.653 s |
| the same, 5-parameter Jacobian | 1.27 / 2.68 s | 1.30 / 2.78 s |
| compile on one core, forward / Jacobian (16 layers) | 6.0 / 12.5 s | 10.4 / 18.4 s |
| A100, 48 streams, 16 layers, 24 views; columns/s, forward / 7-parameter Jacobian: batch 1 | 157 / 79 | 108 / 68 |
| batch 32 | 980 / 290 | 861 / 270 |
| batch 128 | 1254 / 297 (peak 18.5 GB) | 1214 / 282 (23.4 GB) |

The eigen step and block Thomas, which both share, take 76–82 % of a call on one core. A 2–6 % gain per call does not
pay for a second solver: the persistent compilation cache absorbs the compile times, operations need isotropic sources
(thermal emission at 3.7 µm) and BRDFs, which `jaxdisort` has, and one solver lets fixes reach the branch by merge.
The rebuilt forward equals the pruned one at the retrieval configuration (three states, with and without the
correction; `stage2_runs/rebuild_check`): reflectances to 3e-12, Jacobians to 7e-9 of their largest entry, in the r_e
columns of the nearly conservative 1.038 µm band, where the derivative's rounding error is of that size.

**Retrieval machinery** (2026-12-14). Ported and rewritten to the branch's conventions:
- Modules: `optics_table` (the Mie table), `noise_model`, `vocals_io`, `osse_config` (the observing system and the
  signature that gates every cache), `layers` (the layering and its error estimate), `retrieval_oe` (the forward model
  on `jaxdisort`; priors; the LM; the hybrid test and greedy selection; the posterior; W1 and the best-fit
  adiabat), `runtime_setup` (core pinning, slot registry under `~/.jaxdisort_core_slots`).
- `scripts/retrieval_worker.py`, one profile end to end: the v_e error term (optional), the τ_bot pre-retrieval, the
  two-point retrieval, the hybrid test and greedy selection at the two-point solution with the veiled core's knots,
  and the multi-point retrieval if the test fires. Each retrieval runs to the campaign stop, the LM's ordinary rules (no step lowers J, J falls by
  less than 1 %, the step is below 2e-3 relative, or 12 iterations), then on to the tight stop, the Newton decrement
  √(gᵀH⁻¹g) ≤ ε/3 (or 50 more iterations), so that its answer does not depend on where the optimizer stopped; the
  candidate pool is built at the tight solution. Every stage is stored atomically, keyed on its configuration, and
  every LM run checkpoints each iteration, with its convergence, so a converged run resumes as converged. The
  sidecars record the layering and its error at each solution.
- `generate_osse_radiances.py` (*Truth radiances*); `retrieval_analysis.py`; `plot_retrieved_profile.py` (the standard
  r_e(τ) figure); `export_truth_bundle.py`, which writes the profiles read from the VOCALS-REx flight netCDFs as one
  npz bundle that `vocals_io.load_all_profiles` reads in their place (`VOCALS_DATA`), so that machines without the
  netCDFs can run the workers.
- Tests: the fast suite (`pytest`) adds `layers_test.py` (8 tests) and `retrieval_oe_test.py` (19) to
  `main`'s; the retrieval test is opt-in (*Retrieval test*). The hybrid test is checked on
  forward-modeled kinked C-shapes: the adiabat with r_e lowered by a fraction at the top, r_e⁵-linear down to a kink
  at τ = 1. In a 4-band, 12-view system with 1 % noise, the adiabat fires neither criterion, the insertion criterion
  fires from a C between 10 % and 20 % deep, the χ² gate from one between 30 % and 40 % (`stage2_runs/proto/
  c_threshold`). In the 2-band, 4-view system of the other tests, no C fires either, up to the 54 % that the table's
  r_e range allows (χ² 5.3 against a gate of 6.1; best predicted Δχ² 0.34). Greedy's implementation is checked
  against its definition: at each step its choice is the candidate whose addition, recomputed directly, most raises
  the DOFS.

**Layering** (Steps 2–3, 2026-12-14/15; the corrected forward from 2026-12-16). Discrete ordinates need homogeneous
layers, and the profile is continuous: r_e⁵ is linear in s = τ/τ_bot between the knots (the nodes and the base).
Every knot is a layer edge; the interpolating layers between knots only resolve the profile. A layering's error is
estimated in noise units by (4/3)‖S_ε^(−1/2)(y_L − y_2L)‖₂, with every layer halved in y_2L (the Richardson estimate of
a second-order discretization, `layers.layering_error`; `LAYERING_AND_STREAMS.md`, section 2). For a well-fitting
retrieval it bounds the bias in posterior σ, in every direction, to first order. Methods compared against converged
references on 110 retrieval states of the 12 test profiles (two-point, multi-point, re-mesh and oracle solutions,
noise-free and noisy), 375 synthetic states, 84 adiabats, the candidate-pool states and the 125 truths
(`stage2_runs/study`):
- **Placement.** Step 2 put 32 interpolating layers at edges τ_bot·u² for u in equal steps, finer at the top where the
  reflectances are most sensitive, each layer carrying the optics at its midpoint. Edges at equal steps of
  ln(0.35 + 0.55τ) do better: 0.35 + 0.55τ is the observing system's depth resolution (`RETRIEVAL.md`, *Node
  selection*), so every layer spans the same share of a resolution width; the knots are kept and each knot interval
  gets at least one layer. The one layer count that meets ε = 0.1 on all 110 states is 48 this way, against 65 for u²
  with 2 Gauss points and 97 for u² at the midpoint.
- **Depth resolution.** 0.35 + 0.55τ was fitted to the half-mass widths of the averaging-kernel rows at τ 0–8 of 4 thick
  clouds, with 24 views and the earlier forward model. Refitted with 32 views and 64 streams (2026-12-21;
  `stage2_runs/refit`, state ln r_e on the truth samples down to τ 8, linearized at the truth): 0.351 + 0.570τ on the
  same 4 profiles, 0.355 + 0.578τ on 11; over the variants (the prior's correlation length 0.5 or 0.05, τ_bot fixed or
  retrieved) 0.31–0.37 + (0.53–0.60)τ. On the 11 profiles the old line misfits the widths by at most 1.10 times the
  refit's root mean square, so it is kept.
- **Gauss points.** Averaging each layer's ω and ωχ_ℓ over 2 Gauss points cut the layers needed 1.3–2 times at no
  measurable cost (+0.1 % of a forward at 50 layers); 3 points gained nothing.
- **Per-run tiers** (adopted; `retrieval_oe.choose_layering`, `gauss_newton_oe`, `layers.tier`). Layer counts come from
  the ladder 8, 12, 16, 24, 32, 48, … (`layers.LADDER`, steps of ×1.5 and ×4/3: two interleaved doublings, so that every
  count's halving is on it). Each LM run starts from the coarsest count (8, or the knot intervals if more), and while
  the estimate exceeds ε it takes the count the estimate predicts for a second-order error (user's pick, 2026-12-21,
  over starting from 16 and trying a predicted coarser count once: on the 12 test profiles the same layer counts and
  answers, in 9 % less time warm and 5 % less cold). The run holds that layering, since the LM needs a smooth forward;
  while the error at its solution exceeds ε, the run goes on at the count the estimate predicts. The estimate bounds the
  bias only for a good fit: at 10 stored solutions the shift from 32 to 64 layers was 0.82–1.15 of the estimate for
  χ² ≤ 2.4, but 1.2–4.0 for χ² 21–64, as the Jacobian's layering error times the residual adds to it. So each stage's answer
  also gets the full first-order check (`layering_shift`), and the tight stop goes on at the count it predicts while it
  exceeds ε. A batched LM would group pixels by node and layer count.
- **SHDOMPP-style splitting** (not adopted). After Evans' `shdompp.f90`: from the knots, every layer whose halving
  moves the reflectances by more than a threshold is split, round after round. It costs 27–315 forwards per case,
  about one LM run, and ends with no fewer layers than per-run tiers, at arbitrary counts (more compiled shapes).
- **Richardson pairs** (not adopted): the forward (4 y_2T − y_T)/3. Its error is a median 5 % (1–19 %) of its 2T
  member's, but a pair cannot estimate its own error: checked by the 2T member's estimate it costs 1.5 times a single
  tier; unchecked, half.
- **The corrected forward** (adopted 2026-12-21: `RetrievalForward(correction=(16, 2))`,
  `osse_config.LAYER_CORRECTION`). When a low stream count N_lo has nearly the same layering error as 64 streams
  (`LAYERING_AND_STREAMS.md`, section 3), G(L) = F_64[q_L] + F_{N_lo}[q_{2^k L}] − F_{N_lo}[q_L] corrects the
  64-stream forward's layering error with the cheap model. With N_lo = 16 and k = 3 (2026-12-16) it needed half the
  64-stream layers or fewer at the uncorrected forward's reliability; end to end the retrieval took 0.65 of the
  uncorrected forward's time with a warm compilation cache, 0.89 cold.
- **The stream count of the correction, and the tier ladder** (2026-12-21; `LAYERING_AND_STREAMS.md`, section 6.3).
  Choosing N_lo per case by checking that its layering error agrees with the next stream count's does not beat a fixed
  N_lo = 16 (total per-call work 0.44–0.51 of the uncorrected forward's with k = 2, which does as well as k = 3). Tiers
  in steps of ×1.5 cut the work by 16–19 % for the uncorrected forward and 6–16 % for the corrected one, with twice the
  compiled layer counts. Together, 0.38–0.48 of the uncorrected forward's work on ×2 tiers.
- **ε = 0.1** posterior σ. In radiance, ε = 0.03 was 0.001–0.01 % (an error spread over the 288 measurements, or in
  one), against the 0.1–1 % that matters in operations; 0.1 is 0.002–0.04 % and adds at most 1 % to the error
  variance, with about half the layers (per-run counts averaging 24.9 against 48.5 on 110 states).

**Re-meshing** (Step 5, 2026-12-15, at 48 streams; `stage2_runs/remesh`, `stage2_runs/proto/remesh_study.py`). Does
node selection depend enough on where it is linearized to need re-meshing? For each case: the pipeline (the hybrid
test and greedy at the two-point solution, then the multi-point retrieval A); one re-mesh (greedy again at A's
solution, then the retrieval B on the new nodes), iterated to a fixed point or 3 passes; and the oracle (greedy at the
truth). All retrievals start from the same point with the same prior. 96 runs: the 12 test profiles, 33 kinked
C-shapes (τ_bot 3, 8 and 20; kinks at τ 0.5–4; r_e lowered 15–50 % at the top) and 3 adiabats, each noise-free and
with one noise draw.

| | test profiles, noise-free / noisy | C-shapes, noise-free / noisy |
|---|---|---|
| the hybrid test fires | in 3 / 4 of 12 | in 32 / 32 of 33 |
| one re-mesh changes the nodes | in all of these; shift median 0.5 / 1.0 resolution widths | in all; about 1 width |
| ... and moves the retrieval (posterior σ, median) | 1.3 / 2.3 | 6.8 / 8.8 (over 1 σ in 32 / 31) |
| W1 of B over that of A, median (better in) | 0.98 (2 of 3) / 1.23 (0 of 4) | 0.89 (17 of 32) / 2.15 (12 of 32) |
| the same after the last pass | 1.10 / 1.23 | 0.92 (17) / 0.92 (18) |
| a fixed point within 3 passes | 2 of 3 / 3 of 4 | 7 / 4 of 32 (2 cycles each) |
| W1 of the oracle over that of A, median (better in) | 1.04 (0 of 2) / 0.78 (2 of 3) | 1.05 (12 of 27) / 1.11 (10 of 28) |
| one re-mesh costs, of the pipeline | 0.62 / 0.55 | 0.52 / 0.61 |

The adiabats never fired the test. Selection does depend on the linearization point, since re-meshing moves the
C-shape retrievals by many σ, but re-meshing does not turn that into better retrievals, rarely converges and costs
about half a pipeline per pass; even selection at the truth retrieves no better.

**Streams, Fourier modes and views** (Step 6, 2026-12-15/16; `stage2_runs/nquad`, `stage2_runs/separability`,
`stage2_runs/streams_literature.md`).
- Modes. With the TMS term carrying all of the single scattering (*ToA forward*), 32 modes are within 7e-9 (relative)
  of 48 at 48 streams, and within 0.003 noise units of 64 at 64 streams (24 modes: 0.12; 16: 0.78; 22 realistic
  states, 32 views).
- Streams. Against 256 streams (224 → 256 moved a median 0.12 noise units), linearized at the 12 test answers, 48
  streams bias them a median 0.19 posterior σ (at most 0.79), 64 streams 0.13 (0.45) and 96 streams 0.08 (0.17), at 21
  views outside the glory; with the 3 views within 3° of backscatter, 48 streams reach 3.1 σ. At the 32 views, 64
  streams err a median 2.2 noise units (at most 3.8), 0.07 % rms in radiance (a profile's worst point: a median 0.24
  %, at most 0.62 %), and bias the answers a median 0.26 σ (at most 0.59). The error is largest in thin clouds, the
  non-absorbing bands and at scattering angles of 160–175°: multiple scattering near backscatter, which TMS does not
  correct.
- **64 streams stay; a fixed stream correction is a possibility, not adopted** (2026-12-22; `stage2_runs/streams`): at
  most a check in research, not for operations. F₂₅₆(x̂) − F₆₄(x̂), evaluated once at the two-point answer x̂ on its
  own layers, would be added to the 64-stream forward as a constant. Over the 125 profiles, linearized at the
  two-point answers (bias in posterior σ, in its worst direction; false and missed insertions against an exact
  forward, which fires on 35):

  | Streams | error, noise units, median (largest) | bias, median (largest) | bias > 0.3σ | insertions false / missed | forward per layer, 9 bands, one thread |
  |---|---|---|---|---|---|
  | 48 | 2.6 (4.6) | 0.15 (0.81) | 13 % | 6 / 2 | 0.17 s |
  | 64 | 2.2 (3.7) | 0.28 (0.60) | 42 % | 5 / 0 | 0.27 s |
  | 96 | 1.5 (3.3) | 0.02 (0.15) | 0 % | 2 / 1 | 0.65 s |
  | 128 | 1.2 (2.9) | 0.06 (0.38) | 1 % | 0 / 0 | 1.1 s |
  | 64 and the correction from 128 | 1.2 (3.0) | 0.06 (0.39) | 1 % | 0 / 0 | 0.27 s |
  | 64 and the correction from 256 | 0.13 (1.2) | 0.02 (0.20) | 0 % | 0 / 0 | 0.27 s |

  - The bias does not fall steadily with the stream count (48 beats 64, 96 beats 128): it is the part of the error
    that looks like a change of state, and that part changes sign. A low bias at one count is no guarantee.
  - Solved in full on 16 profiles (32 modes, without the floor on f below), the correction leaves the two-point
    answers within 0.003σ, and 10 multi-node answers within a median 0.03σ (at most 0.09σ), of those with the
    correction re-evaluated at the answer; at 64 streams they are off by up to 0.68σ and 0.79σ.
  - More streams for some profiles only would need a predictor of the bias. The size of the stream error is a poor one
    (rank correlation 0.2–0.4); a trial forward at 96 streams, projected on the state, finds 49 of the 52
    profiles above 0.3σ, but then the correction is already paid for.
  - It costs 27–70 s per profile on one thread (9 bands, 8 or 12 layers, 32 modes), once.
  - It needs a positive floor on f. The NT corrections, which make the single scattering exact whatever the number of
    modes, are off where no layer truncates (f = 0 throughout); at 256 streams that is common, and 32 modes then err by
    0.3–0.8 noise units (three profiles). With f ≥ 1e-12 they err by 0.03–0.05.
- **Does the 64-stream bias matter in operations?** (`stage2_runs/streams/budget.py`; linearized, 124 profiles.) It
  depends on how the other forward-model errors correlate between views. With the 0.7 % and 2.7 % of Buggee and
  Pilewskie (2025) added to S_ε, independent or correlated over 10° of zenith, 4–6 % and 0–4 % of the profiles stay
  above 0.3σ (41 % without); common to a band's views, as a calibration error is, they change nothing. The stream
  error's own second moment over the other flights, added to S_ε, leaves a median 0.11σ (at most 0.42; 2 % above
  0.3σ) and widens σ by at most 3 %, at no extra solve.
- **Fewer streams are no route to operations** (`stage2_runs/streams/lowstream.py`). 32 streams cost 4 times less per
  layer than 64 and bias the answers a median 0.66σ (at most 2.4); 16 cost 42 times less, 3.0σ (9.2). With one
  256-stream correction, 32 streams keep a median 0.03σ (at most 1.2; 4 % above 0.3σ). Operational multi-view
  retrievals are 10³–10⁴ times cheaper than ours, with radiative transfer that is simplified, tabulated or emulated;
  the literature agrees on no one route (`stage2_runs/streams_literature.md`).
- Practice (`LAYERING_AND_STREAMS.md`, section 4): DISORT's documentation advises at least 16 streams for intensities
  and libRadtran defaults to 16; the MODIS Collection 6 cloud tables use 64, with exact single scattering; TMS
  reflectances of a water cloud err 0.26–0.44 % at 16–128 streams, flattening near the glory and cloudbow (Korkin et
  al. 2012), as ours do (0.07 % rms at 64); benchmarks run 360–720 streams. 256 streams are not converged where δ-M still
  truncates the phase function: the largest droplets need 512–1024 streams at 0.55–1.24 µm, and 256 → 512 moved the
  reflectances by up to 0.39 noise units on a large-droplet profile at 0.55 µm (512 → 1024: 0.015).
- Cost on one core (9 bands, 32 layers, forward / 5-parameter Jacobian): 48 streams and 32 modes 2.5 / 10.7 s, 64 and
  32 4.4 / 19.1 s, 96 and 32 10.4 / 63.0 s; linear in the layers and in the modes.

**Truth radiances** (`generate_osse_radiances.py`; `data/osse_radiances_do_9band_ve0.029.npz`, signature
ffbe8be1a91fee50). Discrete ordinates through each in-situ profile, every sample a knot, with the layering converged
(error estimate ≤ 0.01 noise units), a stream correction to 256 streams and 96 Fourier modes at the start layering, and
its resolved part where 256 streams still truncate the phase function (truncation fraction above 1e-6: 512 streams at
0.55–1.24 µm, 1024 at 0.55 µm for the largest droplets; on 4 layers, which moves it by at most 0.0003 noise units
against 32). Their errors are negligible against the retrieval's own 64-stream error, a median 2.2 noise units: computed
directly at 256 streams, three profiles differ from the composed truths by at most 0.0012 noise units. A fourth (93)
differs by 0.019, all at 0.55 µm; the composed truth is the converged one there (recomputed, it moves by 4e-5, and its
stream correction by 1.4e-4 from 64 to 128 layers), so the outlier is that direct run. The resolved part moved them by
a median 0.05 noise units (at most 0.7) and left the 64-stream error unchanged.

**Campaigns** (`scripts/retrieval_campaign.py`; 2026-12-22, one A100-SXM4-40GB with 12 hardware threads;
`stage2_runs/batch/gpu`). The 125 profiles: 4.0 min, 6.9 with an empty compilation cache, against 110 on 16 hardware
threads with one pinned process each and no GPU; 3.0–3.7 min for each further campaign in the same process
(`stage2_runs/tuning/campaigns.py`). With the current defaults, noise-free: 40 with a multi-node stage, the layering
checks at most 0.098, every answer at the tight stop (92 after 31 iterations, the others within 20).
- The answers equal those of a CPU to a median 4e-9 in ln x (at most 6e-7).
- Knot intervals due equal shares of the layers are common, since the candidates lie at equal steps of depth resolution.
  The upper one gets the odd layer (`layers.depth_resolution_edges`): left to rounding, it differed between CPU and GPU.
- The insertion test of four profiles (72, 77, 96, 125) lies within 0.05 of its threshold of 2, where the pool's layering
  can decide it; in the campaign 72, 96 and 125 fire.
- Units per second on the GPU (64 streams, corrected forward; a unit is one band of one profile):

  | Layers | units per call | reflectances | 3 Jacobian columns | GPU memory (Jacobian) |
  |---|---|---|---|---|
  | 8 | 72 | 990 | 400 | 6.5 GB |
  | 24 | 24 | 265 | 117 | 5.3 GB |

  The 16 CPU processes reach 45 and 14 on 8 layers.
- 77 % of the places in the calls are filled, and the GPU is computing for 180 of the 211 s between the first call and the
  last; the rest is mostly tracing and loading the 12 compiled functions. A function compiles in 19–42 s alone.
- Two runs on the GPU give the same bits.
- The 12 test profiles: 1.6 min on the GPU; without one, 13.1 min on 10 hardware threads (first run of the functions), where
  the pool of processes took 12.2 on 16.
- Not adopted: 5 columns per unit (an estimated 10 % more GPU time over the campaign's Jacobians); XLA's autotuning off
  (compiles in 28 instead of 42 s, runs 8 % slower).

**Retrieval test** (`pydisotest/retrieval_test.py`, opt-in: name the file, or `--jaxdisort-tests=all`). A campaign
of 12 test profiles (the thinnest, the thickest and the most jagged), noise-free; then three checks: every profile is
retrieved and both stages' answers meet the layering tolerance in full; each final answer moves by at most ε + 2ε/3
posterior σ when re-solved, from itself, on every layer halved twice (ε for the layering, ε/3 for each of the two tight
stops); the analysis and the standard figures run: 3 passed in 2.6 minutes, warm, with the
campaign (1.5) and the re-solves (0.9) batched on the GPU; the re-solves one after another on 12 hardware threads made it
19. Without a GPU the batched re-solves take 7.4 minutes on 6 hardware threads, compilation included. With one process per profile, 6 at once, the
corrected forward, ×1.5 tiers and the resolved truths (2026-12-21, cold compilation
cache): 3 passed in 34 minutes; per profile a median 7.1 minutes (4.8–16.7; the uncorrected forward on ×2 tiers 9.5,
2026-12-16); 8 or 12 layers per stage (uncorrected 16 or 32); layering checks at the answers at most 0.088 (estimate)
and 0.081 (full); the same nodes, χ² and W1 as the uncorrected forward, whose answers are a median 0.03 posterior σ away
(at most 0.09; `stage2_runs/retrieval_test_rebuild`). Warm, as in operations: 23 minutes; per profile a median 4.1
minutes (2.6–8.5), in all 0.55 of the uncorrected forward's time (warm, 2026-12-16).
