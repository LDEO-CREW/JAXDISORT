# JAXDISORT: branch `f32` (work in progress, not ready for use)
This branch holds a single-precision version of JAXDISORT, the JAX port of
[PythonicDISORT](https://github.com/LDEO-CREW/Pythonic-DISORT) 2.0.3. It is under consideration and its development is
deferred: it is not finished, its tests have not been re-tuned to float32, and **GitHub Actions does not run its
tests**. For JAXDISORT itself (double precision, tested), use the `main` branch, whose README documents the interface,
usage, tests and installation. They are the same on this branch.

Please cite the Journal of Open Source Software paper of PythonicDISORT, https://doi.org/10.21105/joss.06442,
if you use JAXDISORT. You may contact me, Dion, through dh3065@columbia.edu.

# Purpose
JAXDISORT on `main` computes in double precision, which suits GPUs with fast float64 (e.g. NVIDIA A100 and H100).
Such GPUs are rare and growing rarer: most compute float64 many times slower than float32 (e.g. about 1:64 on the A40).
This branch computes in float32, except the eigenproblems, which stay in float64 as in Stamnes' DISORT (in plain
float32, radiances on a GPU are off by 3% to 33%).

Measured against `main` on an A100 (the retrieval configuration of `pydisotest/JAX_throughput.py`; details in
`docs/PORT_NOTES.md`, *Part 2 exploration*):
* Speed: 17% to 36% more columns per second at batches of 32 or more (16 to 64 layers, forward and 7-parameter
  Jacobian), 3% to 10% at batch 1; the float64 eigen step, half of the GPU time, caps the gain. A batched Jacobian of
  128 columns takes 17.6 GB instead of 23.4 GB. GPUs with slow float64 should gain much more (not measured).
* Accuracy: top-of-atmosphere radiances within 3e-6 to 9e-5 relative of float64 (Stamnes' single-precision DISORT:
  4e-6 to 4e-5); Jacobians within 3e-5 to 3e-4 of each column's largest value, up to 2e-2 in weakly sensitive
  directions. The comparisons with Stamnes' DISORT in the tests pass.

# Differences from `main`
* Inputs are rounded to float32 and outputs are float32. `import JAXDISORT` does not enable `jax_enable_x64`; instead
  it sets, for the whole process, `jax_explicit_x64_dtypes = "allow"` (for the float64 eigen step) and
  `jax_default_matmul_precision = "highest"` (otherwise NVIDIA GPUs compute float32 matrix products in TensorFloat-32,
  accurate to about 1e-3).
* Two thresholds are re-tuned to float32: `_RESONANCE_SHIFT` 1e-3 (1e-6 on `main`) and `_FOURIER_ERROR_FLOOR` 1e-6
  (1e-8); the others keep their float64 values.
* `subroutines._legendre_p_all` stays: in float32 the table of associated Legendre functions, which `main` uses instead,
  errs by up to 7e-4 at degree 1535 (at scattering angles of 0 and 180 degrees), against 3e-6.
* The integrals along a path for intensities at interpolated angles are all evaluated through `exprel`; `main`'s other
  formula cancels over thin layers in float32 (intensities off by up to 2% at a total optical thickness of 1e-3, against
  5e-6).

# To finish
Details are in `docs/PORT_NOTES.md`, *Part 2 exploration*.
* Re-tune the test tolerances to float32 (the tests still use those of float64), then re-enable GitHub Actions.
* Run the `jit` and `vmap` test modes.
* Decide between the two process-wide JAX settings above and the same settings scoped to JAXDISORT's functions.
* Carry over the changes `main` has made since this branch split from it.

Like `main`, this branch was written by Claude Opus 5.5 and has not yet been reviewed by a human.
