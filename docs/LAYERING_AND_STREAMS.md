# Layering and stream errors of the discrete-ordinate forward: separability, and a corrected forward

Status: draft for review (2026-12-16; section 6.3 and the check of section 5, 2026-12-21). The corrected forward with
16 streams, k = 2 and tiers in steps of ×1.5 is the retrieval's forward since 2026-12-21. Study scripts and data:
`cloud_profile_retrieval/stage2_runs/separability/` (`SUMMARY.md` holds the full tables); the stream-count literature:
`stage2_runs/streams_literature.md`.

## 1. Setting

The forward model (`retrieval_oe.RetrievalForward` on `jaxdisort`, RETRIEVAL.md section Forward) solves the plane-parallel radiative transfer equation in the
optical-depth coordinate τ ∈ [0, τ_b] for a cloud whose optical properties vary continuously with depth: the
single-scattering albedo ω(τ) and the phase-function moments χ_ℓ(τ), both functions of r_e(τ). Write

  q(τ) = (ω(τ), ω(τ)χ_1(τ), ω(τ)χ_2(τ), …),

the quantities the equation contains linearly: the scattering source is ω Σ_ℓ (2ℓ+1) χ_ℓ P_ℓ, and with δ-M scaling
(Wiscombe 1977), whose truncation fraction is f = χ_N, the scaled equation in the original τ has extinction 1 − ωχ_N
and scattering moments ωχ_ℓ − ωχ_N: still affine in q. The Nakajima–Tanaka TMS term (Nakajima and Tanaka 1988) is the
single scattering ∫ (ωP)(τ) exp(−a τ′(τ)) dτ with τ′(τ) = ∫_0^τ (1 − ωχ_N): a smooth functional of q.

Two approximations make the problem computable:

- **Layering.** L homogeneous layers I_j = [τ_{j−1}, τ_j] of thicknesses h_j, every knot of the profile an edge; each
  layer carries the average of q over it (2 Gauss points). The layered medium q_L is piecewise constant. Within a
  layer, discrete ordinates solve the equation exactly (eigen-decomposition and boundary conditions; Stamnes et al.
  1988): there is no discretization of d/dτ, only the replacement of q by q_L.
- **Streams.** N streams (double-Gauss quadrature, N/2 nodes on each half-range), δ-M truncation at χ_N, and TMS.

Let F_N[q] be the N-stream reflectances (all bands and views) of the medium q and F[q] the exact ones. Then

  F_N[q_L] − F[q] = s_N + e_N(L),  s_N = F_N[q] − F[q] (stream error),  e_N(L) = F_N[q_L] − F_N[q] (layering error).

Layering and streams are **separable** where e_N(L) does not depend on N. The **coupling** of N to a reference
stream count M is c_{N,M}(L) = e_N(L) − e_M(L), and its relative size ρ_{N,M}(L) = |c_{N,M}(L)| / |e_M(L)| is the
fraction of the layering error that an N-stream correction gets wrong: F_M[q_L] + (F_N[q_L′] − F_N[q_L]) with a
converged layering L′ errs by c_{N,M}(L) (plus e_N(L′)) instead of e_M(L). Norms are in noise units, |·| =
‖S_ε^(−1/2) ·‖₂ with the band-calibrated S_ε (RETRIEVAL.md section Error model).

## 2. The layering error is second order

In outline; appendix A has the proof, uniform in the stream count, and its numerical check.

Let K_N(τ) be the Fréchet derivative of F_N at q (the weighting functions; one row per measurement) and δq = q_L − q.
Then

  e_N(L) = ∫ K_N(τ) δq(τ) dτ + R_N,

with R_N quadratic in δq. Because each layer carries the average of q, δq has zero mean on every layer, so the
first-order term sees only the variation of K_N within a layer. With s = τ − τ_j^mid,
δq = −q′ s + q″ (h_j²/24 − s²/2) + O(h³), and

  ∫_{I_j} K_N δq dτ = −(h_j³/12) K_N′ · q′ + O(h_j⁵)

(the q″ term integrates to zero). Summed over the layers with a mesh density h(τ),

  e_N(L) = −(1/12) ∫ h(τ)² K_N′(τ) · q′(τ) dτ + O(h³) = h² C_N[q] + O(h³).

The quadratic remainder is of higher order: the transport Green's function between depths τ and τ′ integrates
e^{−|τ−τ′|/μ}/μ over directions, a logarithmically singular kernel (E_1) on the diagonal; with δq of amplitude O(h)
and zero mean per layer, its self-interaction within a layer is O(h⁴), O(h³) in total (up to ln(1/h), appendix A.5). The single-scattering part
enters at second order only through δτ′ = ∫ δ(ωχ_N), whose amplitude is O(h²). The kernel's own singularity at the
cloud top, K′ ~ ln(1/τ) from grazing directions, makes the first layer's term O(h³ ln h), which is also subleading.

Measured (12 retrieved states, 9 bands, 32 views; reference 128 streams, the layering converged by Richardson
extrapolation from 512 and 1024 layers): |e(L)| = 2.85, 0.69, 0.155, 0.040, 0.0026 noise units (pooled RMS) at
L = 4, 8, 16, 32, 128: a factor 4.0–4.4 per halving. The L-vs-2L estimate (4/3)|F(L) − F(2L)| of
`layers.layering_error` relies on exactly this order.

## 3. The coupling is second order in h with an N-dependent constant

From section 2,

  c_{N,M}(L) = h² (C_N − C_M)[q] + O(h³),  so  ρ_{N,M}(L) → |C_N − C_M| / |C_M|,

independent of the layering to leading order. The constant is the stream error of a functional of the weighting
functions' depth derivatives: separability holds to the extent the N-stream model gets K′ right, not just F.

Measured on the retrieved states (reference 128 streams; ρ pooled over the 12 profiles, worst profile in brackets):

| N | stream error \|s_N − s_128\| (noise units, median) | ρ, L = 4 | ρ, L = 8 | ρ, L = 32 | ρ, L = 128 |
|---|---|---|---|---|---|
| 2 | 197 | 1.33 (3.1) | 0.88 (2.9) | 0.99 (2.9) | 1.03 (2.8) |
| 4 | 54 | 0.54 (1.7) | 0.35 (1.7) | 0.39 (1.7) | 0.40 (1.9) |
| 8 | 22 | 0.25 (1.2) | 0.19 (1.2) | 0.21 (1.2) | 0.21 (1.3) |
| 16 | 9.8 | 0.14 (0.74) | 0.11 (0.73) | 0.11 (0.72) | 0.11 (0.81) |
| 32 | 4.3 | 0.059 (0.35) | 0.045 (0.34) | 0.048 (0.33) | 0.047 (0.37) |
| 64 | 2.1 | 0.022 (0.12) | 0.017 (0.11) | 0.018 (0.11) | 0.018 (0.13) |
| 128 vs 256 | 0.93 | 0.008 (0.03) | 0.006 (0.03) | 0.007 (0.03) | 0.007 (0.03) |

- ρ is flat in L from 4 to 512 layers, as predicted.
- ρ falls with N about as fast as the stream error itself, about 8–10 times the relative radiance stream error: the
  constant weights K′, which is largest near the cloud top, where low orders of scattering and grazing directions,
  the weak points of the angular discretization, dominate.
- The coupling sits where the stream error sits: the 3.7 µm band (absorbing; the weighting functions confined near
  the top) and views 10–15° from backscatter (multiple scattering of the glory and cloudbow structure, which TMS does
  not correct).
- On the in-situ truths (every sample a knot, at their start layering) ρ is about 2.5 times larger: 64 vs 128 streams
  0.002–0.078 (median 0.045). Their layering corrections are only 0.001–0.06 noise units, so the 256-stream truth
  composition (RETRIEVAL.md section OSSE discipline) errs by at most ~0.005 from coupling.
- Fluxes (R, T, absorptance; PythonicDISORT, δ-M, no TMS) separate far better: pooled ρ 0.11–0.18 at 2 streams,
  0.01–0.03 at 4, ≤ 0.01 at 8 (L = 4–32).

## 4. Relation to the error analysis of discrete ordinates

**Combined spatial and angular errors.** Graham, Parkinson and Scheichl (2020), extending Pitkäranta and Scott (1983)
to heterogeneous cross-sections with jumps, prove for the slab problem with isotropic scattering, double-Gauss
quadrature (N points per half-range) and diamond differencing on a mesh of width h:

  ‖φ − φ_{h,N}‖_∞ ≤ C(σ, σ_S) (N^(−1) + h log N + h^η),

for cross-sections piecewise Hölder-η (their Theorem 4.12). Three points bear on this study:

1. The angular rate N^(−1) (their Theorem 4.3) comes from the limited regularity of the solution in μ at μ = 0, the
   degeneracy of the slab equation for directions parallel to the layers. Our radiance stream errors against 128
   streams fall by 2.0–2.5 per doubling of N (54, 22, 9.8, 4.3, 2.1 noise units at 4–64 streams): about first order,
   as there. Fluxes, angular integrals, converge much faster (RMS errors 5e-4, 4e-5, 7e-6, 1e-7 of the incident flux
   at 4, 8, 16, 32 streams).
2. The coupled term h log N comes from the spatial sweep: the diamond-difference error of a cell blows up as h/|μ|
   for fixed h as |μ| → 0 (their Lemma 4.8), so "the angular discretisation cannot be indefinitely refined if the
   spatial discretisation is kept fixed". Layer-analytic discrete ordinates (DISORT; Stamnes et al. 1988) integrate
   the streaming exactly within each homogeneous layer; of their spatial error only the coefficient approximation
   (σ − P_h σ, the h^η term) remains, which is our layering error. With layer averages of a Lipschitz q it is second
   order with a constant independent of N (appendix A.5): the mechanism that couples h and N in their bound is absent.
3. A bound that is a sum of an angular and a spatial term does not make the errors themselves separable: the
   coupling c_{N,M} can be as large as either term and still respect such a bound. Section 3's expansion is what
   makes it small: it is the stream error of K′ projected on the layering perturbation, a product of two small
   quantities.

**Double-Gauss quadrature.** Sykes (1951) introduced Gauss quadrature on each half-range in place of Chandrasekhar's
single Gauss rule on [−1, 1], answering Kourganoff's objection that I(0, μ) is discontinuous at μ = 0; DISORT adopted
it. In a layered medium the same discontinuity appears at every interface: as μ → 0± the intensity at τ_j tends to
the source function on either side of the edge, which differs by the jump of q_L. A half-range rule integrates each
side separately and does not see these jumps; a full-range rule would, at every interface. This is one reason to
expect weak coupling with double-Gauss (not tested with another rule).

**Convergence once the phase function is resolved.** The algebraic rate holds while δ-M truncates: with N streams
the phase function keeps N moments and f = χ_N of it goes into the forward peak; TMS restores its single scattering
exactly, but not its multiple scattering near backscatter. Once N exceeds the phase function's Legendre bandwidth
(about twice the size parameter of the largest droplets), f vanishes and only the quadrature of a resolved field
remains: the error collapses. In the optics table (droplets to r_e = 18 µm), f ≤ 1e-6 needs 128 streams at 3.7 µm,
256 at 1.64–2.26 µm, 512 at 0.86–1.24 µm and 1024 at 0.55–0.67 µm; at 64 streams f is 0.04–0.4 in most bands.
Measured on a coarse layering of two in-situ truths:

- Profile 20 (r_e ≤ 6.2 µm), all bands: 64 → 128 streams moved the reflectances by up to 0.83 %, 128 → 256 by 0.20 %,
  256 → 512 by 7e-8.
- Profile 110 (r_e ≤ 18 µm), 0.55 µm: 256 → 512 by 0.39 noise units (7.9e-4), 512 → 1024 by 0.015 (3.9e-5).

Benchmarks avoid truncation altogether, which is why they run hundreds of streams: Korkin et al. (2012) take as
exact the solution with 2N = K_max + 1 streams, all the phase function's moments. Our truths with the phase function
resolved this way, per band and profile (f ≤ 1e-6: 512 streams at 0.55–1.24 µm, 1024 at 0.55 µm for 13 % of the
profiles; `stage2_runs/truth512/run2.py`), differ from the 256-stream truths by a median 0.05 noise units (at most
0.7), and the 64-stream error against them is unchanged (a median 2.2 noise units).

**Stream counts in practice** (`streams_literature.md`): the DISORT documentation advises ≥ 16 streams for
intensities; libRadtran defaults to 16; Nakajima and Tanaka (1988) aimed at 1 % with 20; the MODIS Collection 6 cloud
look-up tables use 64 with δ-fit truncation and exact single scattering (Platnick et al. 2017); Korkin et al. (2012)
found TMS reflected-radiance errors for a water cloud of 0.44/0.36/0.26/0.27 % at 16/32/64/128 streams (τ = 1),
flattening near the glory and cloudbow; benchmarks run 360–720 (Kokhanovsky et al. 2010; Emde et al. 2015). Lin et
al. (2018) tested δ-M+ only without the single-scattering correction. Our 64 streams err 0.07 % (rms, median
profile), as Korkin et al.'s TMS at 64 for τ = 10 (0.067 %).

## 5. Choosing the layering cheaply

When e_N(L) ≈ e_M(L), a cheap model can choose the layering of an expensive one. The L-vs-2L estimate at N streams,
divided by that at 128 (median [range] over the 12 profiles, L = 4–32): 2 streams 1.6 [0.9, 3.9]; 4: 1.15
[1.0, 2.3]; 8: 1.04 [0.8, 1.8]; 16: 1.02 [0.8, 1.4]; 32: 1.00 [0.9, 1.1]. Conservative in almost every case, and the
tiers step by 2 in L (4 in error).

Whether the condition holds depends on the case, so it is checked rather than assumed. Since ρ is flat in L (section
3), one check at a case's first tier L_1 serves every tier: ρ̂(N, N′) = |d_N − d_N′| / |d_N′|, with d_N = F_N[q_{L_1}] −
F_N[q_{2L_1}], against the next stream count N′ = 2N (no 64-stream solve) or N′ = 64. On the 485 retrieval states of
section 6.1, ρ̂ against 64 streams is a median 0.35 at 4 streams, 0.19 at 8, 0.094 at 16 and 0.034 at 32 (90th
percentile 1.1, 0.55, 0.30, 0.11); between consecutive counts, 0.19 (4 against 8), 0.11 (8 against 16) and 0.075 (16
against 32). Section 6.3 chooses the stream count of the corrected forward with it.

Fluxes do not carry over: the ratio of the radiance layering error (noise units) to the flux layering error varies 35-
to 400-fold over the 12 profiles at every stream count. Fluxes integrate out the angular pattern of the layering error,
which is what the band-calibrated S_ε weights (it forgives a common factor per band).

## 6. A corrected forward

With N_lo cheap streams and k halvings,

  G(L) = F_64[q_L] + F_{N_lo}[q_{2^k L}] − F_{N_lo}[q_L],

errs by G(L) − F_64[q] = c_{N_lo,64}(L) + e_{N_lo}(2^k L) = h² [(C_{N_lo} − C_64) + 4^(−k) C_{N_lo}] + O(h³): still
second order, with the constant cut to about ρ + 4^(−k) of the uncorrected one. The L-vs-2L estimate, the per-run
tiers (`choose_layering`), the solution check and the full first-order check at the answer (`layering_shift`) apply to
G unchanged. Per call it costs L 64-stream layers plus (1 + 2^k) L cheap ones: one 64-stream layer costs 330, 95, 27
and 4.0 layers of 4, 8, 16 and 32 streams in a forward, 280, 87, 24 and 3.8 in a 5-parameter Jacobian (one core, 9
bands, 64 layers; `cost2.py`).

`RetrievalForward(correction=(N_lo, k))`; the retrieval uses (16, 2) (`osse_config.LAYER_CORRECTION`).

### 6.1 Assessment against converged references (the Step 3 case sets)

As the Step 3 study of SHDOMPP-style splitting (PORT_NOTES, Stage 2, Layering): the case sets of that study (485
retrieval states of the re-mesh and timing runs, 84 adiabats, 132 kinked C-shapes, 7 candidate-pool states, 125
in-situ truths), each against a 64-stream reference converged to an L-vs-2L estimate of 0.003 (median 256–512 layers)
and Richardson-extrapolated. Every variant picks the smallest power-of-two tier from 8 layers (knots kept) whose
L-vs-2L estimate meets ε, so the comparison is of the layering source, not of the start rule (`variants.py`,
`report_variants.py`):

- V0: the estimate from the 64-stream forward (production's source).
- V1: the estimate from an N_lo-stream forward; the 64-stream forward runs on the tier picked.
- V2: SHDOMPP-style splitting from the knots with N_lo-stream split tests (a layer is split if halving it moves the
  reflectances by more than a threshold).
- V3: the corrected forward G with its own tiers.

Retrieval states, ε = 0.1 (median / 90th percentile; per-call cost = the corrected forward's 64-stream plus cheap
layers, in 64-stream layers, over V0's):

| Variant | 64-stream layers | true error / ε (median, max; share > 1) | per-call cost vs V0 (forward, Jacobian) | picking cost (64-stream layers) |
|---|---|---|---|---|
| V0 | 32 / 64 | 0.52, 1.04; 0.2 % | 1, 1 | 168 |
| V1, 8 streams | 32 / 64 | 0.52, 1.55; 4.7 % | 1, 1 | 1.4 |
| V1, 16 streams | 32 / 64 | 0.53, 1.18; 2.1 % | 1, 1 | 4.8 |
| V3, 8 streams, k = 2 | 16 / 32 | 0.47, 1.00; 0 % | 0.52, 0.53 | 75 |
| V3, 16 streams, k = 2 | 16 / 32 | 0.46, 1.02; 0.6 % | 0.57, 0.60 | 82 |
| V3, 16 streams, k = 3 | 8 / 16 | 0.45, 1.02; 1.6 % | 0.31, 0.34 | 30 |

- V3 halves the 64-stream layers or better at production's reliability (the estimate's own misses, 0–1.6 % of cases
  at ≤ 1.06 ε, as V0's 0.2–0.8 %). The same holds for the C-shapes (32 → 16 layers with 16 streams) and the
  adiabats (16 → 8, where the 8-layer floor binds).
- V1 picks the same tiers as V0 at about 1 % of the picking cost, but the low-stream estimate is not always
  conservative (up to 1.55 ε with 8 streams): it saves only the checks, which are a small part of a retrieval.
- V2 at a split threshold of 0.01 needs 25 layers (median; 34 at the 90th percentile) with true errors up to 0.12, at
  counts that are not powers of two (more compiled shapes): no better than V0's tiers, as in Step 3 at 64 streams.
- The truths are bound by their knots (64–128 layers): no variant reduces their layers; V3 only lowers their error.

### 6.2 End to end on the 12 test profiles

The worker (`retrieval_worker.py`, noise-free, one pinned core per profile, six at once) in production configuration
and with the corrected forward (16 streams, k = 3, choose_layering starting from 16 layers so that 8 can be reached),
each with its own persistent compilation cache, run cold and then again warm (`e2e.sh`, `compare_e2e.py`):

| | production | corrected forward |
|---|---|---|
| 64-stream layers per stage (24 stages) | 32 (16 on five) | 8 (16 on five) |
| layering error / full first-order shift at the answers | 0.001–0.086 / 0.003–0.083 | 0.002–0.077 / 0.006–0.040 |
| node counts, χ², W1 | — | identical; χ² and W1 within 1 % |
| answers' distance from production's | — | ≤ 0.11 posterior σ (both are within ε = 0.1 of the converged answer) |
| minutes per profile, cold cache (median; total of 12) | 9.5; 117 | 8.1; 104 |
| minutes per profile, warm cache (median; total of 12) | 8.1; 99 | 4.9; 65 |

- Warm, as in operations, the retrieval takes 0.65 of production's time. The LM's own iterations speed up in proportion
  to the per-call cost (13 s against 20 s per two-point iteration on profile 93), but they are about a third of a
  profile; the rest (the τ_bot pre-retrieval, the layering checks, the candidate pool's Jacobian) speeds up likewise.
- Cold, the gain shrinks to 0.89: the corrected forward compiles three solvers per shape.
- Memory mappings (the `vm.max_map_count` limit of 65 530 per process): the corrected forward's workers peaked at
  6 800–13 900 (sampled on 5 of the 12 runs).

### 6.3 The stream count of the correction, and the tier ladder

Two refinements, assessed as in section 6.1 against the same converged references (`ladder2.py`, which keeps every
reflectance; `total_work.py`, `report_ladder2.py`): N_lo chosen per case by the check of section 5, then fixed while the
layering is chosen; and tiers in steps of ×1.5 (8, 12, 16, 24, …) instead of ×2. The measure is the total per-call
work over the cases (the chosen layers times their cost per layer, in 64-stream layers), relative to production (V0
on ×2), at ε = 0.1:

| | retrieval states (485): ×2 / ×1.5 | C-shapes (132) | adiabats (84) | true error / ε: max; share > 1 |
|---|---|---|---|---|
| V0 (production) | 1 / 0.84 | 1 / 0.82 | 1 / 0.81 | 1.01; ≤ 0.2 % |
| V3, N_lo = 4, k = 2 | 0.62 / 0.52 | 0.65 / 0.54 | 0.63 / 0.56 | 1.01; ≤ 1.5 % |
| V3, N_lo = 8, k = 2 | 0.52 / 0.43 | 0.52 / 0.44 | 0.51 / 0.47 | 1.01; ≤ 1.5 % |
| V3, N_lo = 16, k = 2 | 0.44 / 0.38 | 0.45 / 0.38 | 0.51 / 0.48 | 1.02; ≤ 0.8 % |
| V3, N_lo = 16, k = 3 | 0.45 / 0.40 | 0.45 / 0.40 | 0.58 / 0.54 | 1.06; ≤ 0.8 % |
| V3, N_lo by the check: 4 → 8 → 16 or 8 → 16, ρ̂(N, 2N) ≤ 0.1–0.3 | 0.46–0.56 / 0.39–0.48 | 0.46–0.56 / 0.39–0.48 | 0.49–0.57 / 0.45–0.51 | 1.04; ≤ 1.5 % |
| V3, the cheapest of the six (N_lo, k) whose own estimate meets ε | 0.37 / 0.35 | 0.38 / 0.35 | 0.45 / 0.43 | 1.06; 1.2–2.9 % |

- The check works but does not pay. It finds the cases where 4 or 8 streams separate well (at ρ̂ ≤ 0.1, 4 streams in
  16 % of the retrieval states and 8 in 25 %), but what must stay below ε is the coupling, ρ times the 64-stream
  layering error at the tier, which at 8 layers is typically 4–16 ε. There 16 streams (ρ about 0.1) bring it near ε,
  while 4 and 8 streams need the next tier, whose 64-stream layers cost more than the 16-stream correction saves (5 or
  9 times 0.037 of a 64-stream layer per layer, at k = 2 or 3). No choice by the check beats a fixed N_lo = 16 except
  on the adiabats, by 4–6 %, where the 8-layer floor binds.
- Choosing per case the cheapest of the six configurations, each judged by its own estimate, saves another 12–16 %
  on ×2 and 8–10 % on ×1.5.
  Taking the smallest of six estimates favours those that happen to be low, so it exceeds ε more often (1.2–2.9 % of
  cases against ≤ 0.8 %, at most 1.06 ε), and it compiles three times the solvers.
- With N_lo = 16, k = 2 does as well as or better than k = 3: a finer tier now and then, but half the 16-stream layers
  per call.
- Steps of ×1.5 cut the work by 16–19 % for production and by 6–16 % for the corrected forward. They double the
  compiled layer counts (the workers' 6 800–13 900 memory mappings of section 6.2 would roughly double, within the
  limit), and scanned one by one they raise production's picking cost from 168 to 276 64-stream layers (retrieval
  states, median).

## 7. The layering error of the Jacobian

Between knots the Jacobian's layering error is second order too, and separates from the stream error for the same
reason (appendix A.7), except for an erratic first-order remainder from the kinks of the linearly interpolated optics
table. At the 12 test answers (`layering_proof/jacobian_coupling.py`; in noise units per posterior σ,
‖S_ε^(−1/2) δK Ŝ^(1/2)‖, where the Jacobian itself has 1.4–2.1):

| median (largest) | 64 streams alone | corrected forward |
|---|---|---|
| error of the Jacobian | 0.084 (0.48) | 0.015 (0.054) |
| relative change of a posterior σ | 3.9 % (22 %) | 0.6 % (1.8 %) |
| change of the DOFS | 0.006 (0.076) | 0.001 (0.010) |
| bias through the residual, posterior σ | 0.019 (0.14) | 0.004 (0.057) |

- The coupling of 16 to 64 streams is a median 0.10 of the 64-stream Jacobian's layering error (0.02–0.30), as for the
  reflectances at the same states (0.09; 0.03–0.52). So the correction that was designed for the reflectances
  serves the Jacobian equally well.
- The largest bias is at profile 49, whose fit is poor (χ² 39): it scales with the residual. The full first-order
  check at each answer (`layering_shift`) already contains it, and all 125 answers pass.
- The remainder from the table's kinks is within these numbers, so neither a finer table nor more Gauss points is
  needed at ε = 0.1.

## Appendix A. Why the layering error is second order, at every stream count

**What is shown.** For a profile q(τ) that is Lipschitz between its knots, with every knot a layer edge and h the thickest
layer's optical thickness:

1. (A.2) at a fixed stream count N, e_N(L) = O(h²), and the next term is O(h⁴) where q is smooth;
2. (A.4–A.5) the constant of the h² bound does **not** grow with N, although the solver's matrices do;
3. (A.6) the coupling c_{N,M}(L) is h² times the stream error of the weighting functions' depth derivative;
4. (A.7) all of this holds for the Jacobian too.

**The idea in three sentences.** Each layer carries the *average* of q, so the perturbation δq = q_L − q that layering
makes integrates to zero over every layer. A perturbation of size O(h) with zero mean is invisible to anything that is
constant over the layer; the reflectances see it only through how much their weighting functions *change* across the
layer, another factor O(h). That gives O(h)·O(h) = O(h²), and the only work is to show that the weighting functions
change tamely enough, even along grazing directions, where 1/μ is large.

### A.1 The problem as one linear system

Take one Fourier mode; the reflectance is a finite sum of modes. The streams are μ_i with double-Gauss weights w_i > 0
(Σ w_i = 1 over each half-range). In the *unscaled* optical depth τ (downward; μ > 0 is upward), discrete ordinates with
δ-M solve

  μ_i dI_i/dτ = σ I_i − ½ Σ_j w_j p_ij I_j − (I_0/4π) p_i0 D,   μ_0 dD/dτ = −σ D,  D(0) = 1,      (A1)

with extinction σ = 1 − ωχ_N, scattering kernel p_ij = Σ_{ℓ<N} (2ℓ+1)(ωχ_ℓ − ωχ_N) Λ_ℓ(μ_i)Λ_ℓ(μ_j) (Λ the normalized
associated Legendre functions; p_i0 has −μ_0 for μ_j) and D the direct beam. Two devices make everything linear:

- *The beam is a stream.* Its attenuation exp(−∫σ/μ_0) is nonlinear in q, but D itself solves a linear equation.
- *The views are streams of weight zero.* The intensity at a view μ_v obeys (A1) with μ_i = μ_v and scatters into no
  other stream. That is integration of the source function. The TMS term is one more such stream, whose source is
  (I_0/4π)[(ωP)(Θ_v) − p_v0] D, with P the full phase function.

So y = (I_1 … I_N, D, views, TMS) solves the linear two-point problem

  y′ = A(q(τ)) y,  B_0 y(0) + B_1 y(τ_b) = c,                                                        (A2)

and **A is affine in q** = (ω, ωχ_1, ωχ_2, …). This is why the layer averages must be those of ω and ωχ_ℓ, not of χ_ℓ: the
average of A over a layer is then A at the average of q. The layered solver solves y_L′ = A(q_L) y_L with q_L the layer
averages, and it solves it exactly (eigen-decomposition in each layer). Layering is the only error.

### A.2 Fixed stream count

Let G(τ, s) be the Green's matrix of (A2): z′ = A z + g with homogeneous boundary conditions has the solution
z(τ) = ∫_0^{τ_b} G(τ, s) g(s) ds. It exists because the problem has a unique solution. G is smooth in s except at s = τ,
where it jumps by the identity. Write δA = A(q_L) − A(q) and z = y_L − y. Subtracting the two equations,
z′ = A z + δA y_L, so

  z(τ) = ∫ G(τ, s) δA(s) y(s) ds + ∫ G(τ, s) δA(s) z(s) ds.                                          (A3)

*Step 1: two facts about δA.* Its mean over each layer is zero. Its size is ‖δA‖ ≤ (h/2)‖A′‖: a Lipschitz function
differs from its average over an interval of length h by at most (h/2) times its slope.

*Step 2: the zero-mean rule.* For any φ, on a layer I of thickness h with midpoint m,

  ∫_I φ δA ds = ∫_I (φ(s) − φ(m)) δA(s) ds,  so  |∫_I φ δA| ≤ (h/2)‖φ′‖ · (h/2)‖A′‖ · h = O(h³).

One factor h is the size of δA, one is the change of φ over the layer, one is the layer's length. Over the ~1/h layers
the total is O(h²).

*Step 3: a crude bound.* From (A3), ‖z‖ ≤ γ‖δA‖(‖y‖ + ‖z‖) with γ = max_τ ∫‖G(τ, s)‖ ds. Once γ‖δA‖ ≤ ½, ‖z‖ = O(h).

*Step 4: the sharp bound.* The first integral of (A3) is O(h²) by step 2 with φ = G(τ, ·) y. The one layer that contains
s = τ, where G jumps, gives at most h · O(h) = O(h²) by itself. The second integral is ≤ γ · O(h) · ‖z‖ = O(h²) by step 3.
So ‖z‖ = O(h²) at every depth.

*Step 5: the leading term.* At the top, τ = 0 is an edge and G(0, ·) has no jump inside a layer. With step 4, the second
integral is now O(h) · O(h²) = O(h³), so

  e_N(L) = ∫ K_N(s) · δq(s) ds + O(h³),  K_N(s) · δq := [G(0, s) A_lin(δq) y(s)]_view.                 (A4)

(A_lin is the linear part of A.) This identifies K_N as the weighting function, the derivative of the reflectance with
respect to q(s). With x = s − m and q smooth, δq = −q′x + q″(h²/24 − x²/2) + O(h³) and K_N = K_N(m) + K_N′x + …, so

  ∫_I K_N · δq ds = −K_N′ · q′ ∫ x² dx + O(h⁵) = −(h³/12) K_N′ · q′ + O(h⁵),                          (A5)

the result of section 2. The K_N(m) term vanishes by the zero mean; the cubic products vanish or are O(h⁵) by symmetry.

*Step 6: the next order.* In the second integral of (A3), z varies within a layer by ∫_m^s δA y ≈ −A′y(m) x²/2, which is
even in x, while δA ≈ −A′x is odd: their product integrates to zero at leading order. The remainder is therefore O(h⁴)
where q is smooth, which is why the error falls by so nearly 4 per halving and why the Richardson factor 4/3 works.

*Remark (a known result in disguise).* Replacing A by its average on each step and taking the exponential is the
first term of the Magnus expansion; the first neglected term, ½∫∫[A(s), A(s′)], is O(h³) per step. The layered solver is
the second-order Magnus integrator for (A2) (Blanes et al. 2009).

### A.3 Why that is not enough

The constants of A.2 contain ‖A‖ ~ 1/μ_min. With 64 streams μ_min = 0.0014, so the argument is only valid for layers
thinner than about 0.001, while the retrieval uses layers of 0.07 to 22. Second order is observed at those thick layers,
and with the same constant at 16 and 64 streams, so the true reason must not involve μ_min. It is this: a grazing stream
does see each layer separately, but it carries little weight (w_i ~ μ_i), and the total effect of all of them is a
*logarithm*, not a power, of h.

### A.4 Three tools

Write u for the diffuse field and use the integral form of (A1). For a source g, let 𝒯g be the field it emits without
scattering, e.g. for a downward stream

  (𝒯g)_i(τ) = ∫_0^τ exp(−(t(τ) − t(s))/|μ_i|) g_i(s) ds/|μ_i|,  t(τ) = ∫_0^τ σ,

including reflection by the surface, and let (𝓜u)_i = ½Σ_j w_j p_ij u_j be the scattering source. Then u = 𝒯(𝓜u + Q), with Q
the beam's source. C stands for constants independent of N and h.

*Assumptions.* (H1) q is Lipschitz between knots. (H2) |p_ij| and |∂p_ij/∂τ| are at most P for every N: true once N
resolves the phase function, whose forward peak is then the bound, and before that because δ-M removes the peak.
(H3) Stability: the solution operator (1 − 𝒯𝓜)^(−1) is bounded in the maximum norm, uniformly in N. *H3 is assumed, not
proved.* For ω < 1 and a non-negative kernel it is immediate, because Σ_j ½w_j p_ij ≤ ω − ωχ_N < σ makes 𝒯𝓜 a contraction; at
ω = 1 escape through the boundaries does the same for a finite slab; for δ-M kernels with negative lobes it is what one
observes. For N → ∞, collectively compact operator theory (Anselone 1971) is the natural route to a proof. Also σ ≥ σ_min > 0, since the truncated fraction ωχ_N is at most about 0.4.

**Tool 1 (sums over streams behave like integrals).** For f ≥ 0 non-increasing on (0, 1],

  Σ_k w_k f(μ_k) ≤ 4.9 ∫_0^1 f(μ) dμ  for every N.

*Proof.* Order the nodes upward and let W_k = w_1 + … + w_k. The Chebyshev–Markov–Stieltjes inequality of Gauss quadrature
(Szegő 1975, section 3.41; Jawecki 2022) says W_{k−1} ≤ μ_k ≤ W_k. For k ≥ 2, f(μ_k) is at most f anywhere on the interval [W_{k−2}, W_{k−1}] to its left, whose
length is w_{k−1}; since w_k ≤ 2.33 w_{k−1}, w_k f(μ_k) ≤ 2.33 ∫ f over that interval, and these intervals do not overlap.
For k = 1, w_1 ≤ 2.57 μ_1 gives w_1 f(μ_1) ≤ 2.57 ∫_0^{μ_1} f. Add the two. (The two ratios were computed for every rule
from 1 to 512 nodes per half-range, `layering_proof/quad.py`; their maxima are the large-N limits.) ∎

Two consequences are used, both from ∫_0^1 min(1, h/μ) dμ = h(1 + ln(1/h)):

  Σ_i w_i min(1, h/|μ_i|) ≤ C h(1 + ln(1/h)),   Σ_i w_i e^(−x/|μ_i|)/|μ_i| ≤ C(1 + ln⁺(1/x)).          (A6)

(The second because e^(−x/μ)/μ ≤ min(1/x, 1/μ). In words: the 1/μ singularity costs a logarithm once it is weighted.)

**Tool 2 (the field's slope is integrable).** Let v(τ) = Σ_i w_i |u_i′(τ)|. Then, uniformly in N,

  v(τ) ≤ C(1 + |ln τ| + |ln(τ_b − τ)|),  so  ∫_0^{τ_b} v dτ ≤ C.  Also |u_i′| ≤ C/|μ_i|.                 (A7)

*Proof.* Let S = 𝓜u + Q be the source; H3 bounds u and S. Integrating 𝒯S by parts, for a downward stream,

  u_i′(τ) = (σ(τ)/|μ_i|) [ e^(−t(τ)/|μ_i|)(S_i/σ)(0) + ∫_0^τ e^(−(t(τ)−t(s))/|μ_i|) (S_i/σ)′(s) ds ].        (A8)

The bound |u_i′| ≤ C/|μ_i| is immediate from u_i′ = (S_i − σu_i)/|μ_i|. The first term of (A8) is the kink that light
entering a scattering medium makes at its boundary; by (A6) it contributes C(1 + |ln τ|) to v. In the second,
S′ = 𝓜′u + Q′ + 𝓜u′. The first two are bounded, and their contribution too. The third contains u′ again. Split its integral at
distance ε from τ:
 - *near* (|τ − s| < ε): it is at most P ∫ C(1 + ln⁺(1/|τ−s|)) v(s) ds. With V = sup v(τ)/(1 + |ln τ| + |ln(τ_b−τ)|) this is
   ≤ η(ε) V with η(ε) → 0 as ε → 0, because a product of logarithms integrates to nothing over a vanishing interval;
 - *far*: integrate by parts to move the derivative from u onto the kernel, which at distance ≥ ε has slope at most
   max_μ e^(−cε/μ)/μ² = C(ε). The result is bounded by C(ε)·max|u|.

So V ≤ C + η(ε)V + C(ε). Choose ε with η(ε) ≤ ½: V ≤ 2(C + C(ε)), which involves no N. ∎

**Tool 3 (free streaming averages out a zero-mean source).** If g_i has zero mean over every layer and |g_i| ≤ a, then
|(𝒯g)_i(τ)| ≤ C a min(1, h/|μ_i|).

*Proof.* The bound C a holds because the kernel integrates to at most 1/σ_min. For the other, the layer containing τ
contributes at most a h/|μ_i|. In every other layer subtract the kernel's midpoint value, as in A.2, step 2: the layer
contributes at most a h times the kernel's change across it. The kernel is monotone in s, so its changes add up to at
most its maximum, 1/|μ_i|. ∎

In words: streams with μ ≫ h cross many layers per mean free path and average the perturbation away; streams with
μ < h do not, but they carry only a weight ~ h.

### A.5 Second order, uniformly in N

**Theorem.** Under H1–H3 there are h_0 and C, independent of N, such that for h ≤ h_0

  e_N(L) = −Σ_j ∫_{I_j} Π_j(s) · K_N′(s) ds + R_N,  |R_N| ≤ C h³(1 + ln(1/h)),  |e_N(L)| ≤ C h²,             (A9)

where Π_j(s) = ∫_{τ_{j−1}}^s δq is the running integral of the perturbation. For q linear in a layer Π_j = ½q′(h_j²/4 − x²),
with mean q′h_j²/12: (A9) is (A5) without assuming that K_N″ exists, which fails at the cloud top.

*Proof.* Let ψ be the adjoint field of the measurement, the field a beam along the view direction would make
(reciprocity). It solves an equation of the same type as u, so Tool 2 holds for it. Let δ𝓛u denote the change of the
right-hand side of (A1) by δq: (δ𝓛u)_i = ½Σ_j w_j δp_ij u_j − δσ u_i + (beam terms). With z = u_L − u, exactly,

  e_N(L) = ∫ Σ_i w_i ψ_i (δ𝓛u)_i ds + ∫ Σ_i w_i ψ_i (δ𝓛z)_i ds.                                         (A10)

*(a) The first integral* is ∫K_N · δq. Π_j vanishes at both ends of its layer (zero mean!), so integrating by parts leaves
no boundary term and gives the first term of (A9). K_N is a weighted sum of products ψ_i u_j (and ψ_i u_i), so by Tool 2

  ∫|K_N′| ds ≤ C(max|ψ| ∫v_u ds + max|u| ∫v_ψ ds) ≤ C,

and |Π_j| ≤ h²·max|q′|/2. Hence this term is ≤ C h². **This is where N drops out.**

*(b) The size of z.* Use the norm ‖g‖₁ = Σ_i w_i max_τ |g_i(τ)|. In it 𝒯 is bounded, 𝓜 maps it into the maximum norm, and
(1 − 𝒯𝓜)^(−1) = 1 + 𝒯(1 − 𝓜𝒯)^(−1)𝓜 is bounded by H3. From z = (1 − 𝒯𝓜)^(−1)𝒯(δ𝓛u + δ𝓛z):
 - Split u in each layer into its mean ū and the rest. δ𝓛ū has zero mean and size O(h), so Tool 3 and (A6) give
   ‖𝒯δ𝓛ū‖₁ ≤ C h · h(1 + ln(1/h)).
 - The rest is at most h·max|u_i′| ≤ C h/|μ_i|, and at most C, so C min(1, h/|μ_i|). Times δ𝓛 = O(h), again
   C h · h(1 + ln(1/h)) by (A6).
 - ‖𝒯δ𝓛z‖₁ ≤ C h‖z‖₁, which moves to the left-hand side once C h ≤ ½. That fixes h_0.

So ‖z‖₁ ≤ C h²(1 + ln(1/h)).

*(c) The second integral of (A10)* is at most max|ψ| · C h · ‖z‖₁ · τ_b ≤ C h³(1 + ln(1/h)). ∎

*The two-point average.* The code averages q over 2 Gauss points. That average errs by h⁴q⁗/4320 where q is smooth, below
everything above. With one point, the midpoint, the average errs by h²q″/24: also second order, and an error of the
same size as (A5). That is why the midpoint rule needed 1.3–2 times the layers and a third point gained nothing.

### A.6 The coupling

Subtract (A9) at N and M: the Π_j are the same, since the layering does not know the streams. So

  c_{N,M}(L) = −Σ_j ∫ Π_j · (K_N′ − K_M′) ds + O(h³ ln(1/h)),  |c_{N,M}(L)| ≤ C h² ∫|K_N′ − K_M′| ds + O(h³ ln(1/h)).

- Both e_M and c_{N,M} are h² times a constant, so ρ_{N,M} is flat in L: section 3's observation.
- The constant is the stream error of K′. It is small because a low stream count that gets the angular distribution of
  the weighting functions right gets their depth slope right too; it is larger than the stream error of the reflectance
  because K′ is largest at the cloud top, where grazing streams dominate.
- *Not proved:* the rate at which ∫|K_N′ − K_M′| falls with N. Measured, ρ halves per doubling of N (section 3).

### A.7 The Jacobian

Work in normalized depth s = τ/τ_bot, where the layer edges are fixed, and let x be one retrieval parameter. The pair
(y, ∂y/∂x) solves

  d/ds [y; ∂_x y] = [ B, 0; ∂_x B, B ] [y; ∂_x y],  B(s; x) = τ_bot A(q(s; x)),

again a linear two-point problem, now with coefficients affine in (q, ∂_x q). Averaging over a fixed layer commutes with
∂_x, so the layered model's derivative solves the same system with *its* coefficients replaced by layer averages: δB and
∂_x δB both have zero mean. The arguments of A.2 and A.5 carry over, with one difference.

*The difference: ∂_x q jumps.* The optics table is interpolated linearly in r_e, so q has a kink, and ∂q/∂r_e a jump J,
wherever the profile crosses a node of the table. q stays Lipschitz (H1); ∂_x q does not. In a layer with a jump,
∂_x δq is of size J instead of O(h). What follows depends on how the averages are taken:

- *Exact averages:* the mean over the layer is still zero, so by step 2 of A.2 the layer contributes at most
  (h/2)|K_N′| · J · h. The jumps add up to the total variation of ∂_x q, whatever the table's spacing, so

    ∂_x e_N(L) = O(h²) uniformly in N,  and  ∂_x c_{N,M}(L) = h² × (the stream error of ∂_x K′).

- *Two Gauss points* cannot average a jump: depending on where it falls between them, the average is off by up to
  0.29 J. The mean is then not zero, and the layer contributes up to 0.29 J h |K_N|: **first order**, with a sign that
  changes from layer to layer and from layering to layering. The reflectances escape this, because averaging a kink
  errs by only O(h J).

So the Jacobian's layering error is second order down to an erratic first-order remainder set by the table (A.8). The
corrected forward G is a sum of such solutions: its Jacobian errs by ∂_x c_{16,64}(L) + ∂_x e_16(4L) and that remainder.

### A.8 Checks

`layering_proof/remainder.py` computes both sides of (A9) on profile 105's answer: e_N(L) directly, and its first-order
term as the directional derivative of the reflectances along q_L − q, on a mesh of 512–1024 layers (RMS over the 32
views, relative; 16 Fourier modes).

| 3.7 µm | error, L = 4 → 64 | remainder R_N, L = 4 → 64 | R_N falls per halving |
|---|---|---|---|
| 4 streams | 4.9e-3 → 1.9e-5 | 1.4e-5 → 7.9e-10 | 7.0, 11, 15, 16 |
| 16 streams | 4.9e-3 → 1.9e-5 | 9.4e-6 → 4.9e-9 | 4.8, 6.8, 7.7, 7.9 |
| 64 streams | 4.9e-3 → 1.9e-5 | 9.4e-6 → 4.8e-9 | 4.7, 6.8, 7.7, 7.9 |

- The first-order term is the layering error: the remainder is 0.3 % of it at 4 layers and 0.03 % at 64. It falls by 3.8 to
  4.06 per halving at every stream count.
- The remainder shows both regimes. With 4 streams the most grazing one has μ = 0.21, the finest layers are thinner than
  that, and R_N falls 16-fold per halving: the h⁴ of A.2. With 16 or 64 streams some streams are always more grazing than a
  layer is thick, and it falls 8-fold: the h³ of the theorem. Its size at 16 and 64 streams is the same to 2 %, as a
  constant independent of N requires.
- At 0.55 µm the same holds, with remainders 0.1 % of the error or less.
- The Jacobian (`layering_proof/order1.py`; 2.26 µm, 16 streams, each layering halved four times from the answer's own
  8 or 12 layers; the factor by which the change falls per halving):

  | Profile | reflectance, 2 points | Jacobian, 2 points | Jacobian, 64 points |
  |---|---|---|---|
  | 93 | 3.5, 4.6, 4.0 | 1.7, 0.9, 2.4 | 4.2, 4.1, 1.9 |
  | 102 | 3.6, 3.5, 3.8 | 1.4, 1.6, 1.5 | 3.5, 4.2, 3.9 |
  | 105 | 4.0, 3.9, 4.0 | 4.7, 1.4, 2.9 | 3.9, 4.0, 3.8 |

  With 64 Gauss points, which nearly average the jumps, the second order is back.

## References

- Anselone, P. M. (1971). Collectively Compact Operator Approximation Theory and Applications to Integral Equations.
  Prentice-Hall.
- Blanes, S., F. Casas, J. A. Oteo, and J. Ros (2009). The Magnus expansion and some of its applications. Phys. Rep. 470,
  151–238.
- DeVore, R. A., and L. R. Scott (1984). Error bounds for Gaussian quadrature and weighted-L1 polynomial approximation.
  SIAM J. Numer. Anal. 21, 400–412.
- Emde, C., et al. (2015). IPRT polarized radiative transfer model intercomparison project – phase A. JQSRT 164, 8–36.
- Graham, I. G., M. J. Parkinson, and R. Scheichl (2020). Full error analysis and uncertainty quantification for the
  heterogeneous transport equation in slab geometry. arXiv:1903.11838 (version of 15 January 2020).
- Jawecki, T. (2022). A review of the Separation Theorem of Chebyshev–Markov–Stieltjes for polynomial and some rational
  Krylov subspaces. arXiv:2205.01535.
- Kokhanovsky, A. A., et al. (2010). Benchmark results in vector atmospheric radiative transfer. JQSRT 111, 1931–1946.
- Korkin, S. V., A. I. Lyapustin, and V. V. Rozanov (2012). Modifications of discrete ordinate method for computations
  with high scattering anisotropy: comparative analysis. JQSRT, doi:10.1016/j.jqsrt.2012.07.022.
- Lin, Z., N. Chen, Y. Fan, W. Li, K. Stamnes, and S. Stamnes (2018). New treatment of strongly anisotropic scattering
  phase functions: the delta-M+ method. J. Atmos. Sci. 75, 327–336.
- Nakajima, T., and M. Tanaka (1988). Algorithms for radiative intensity calculations in moderately thick atmospheres
  using a truncation approximation. JQSRT 40, 51–69.
- Pitkäranta, J., and L. R. Scott (1983). Error estimates for the combined spatial and angular approximations of the
  transport equation in slab geometry. SIAM J. Numer. Anal. 20, 922–950.
- Platnick, S., et al. (2017). The MODIS cloud optical and microphysical products: Collection 6 updates and examples
  from Terra and Aqua. IEEE Trans. Geosci. Remote Sens. 55, 502–525 (and the C6 MOD06 user guide).
- Stamnes, K., S.-C. Tsay, W. Wiscombe, and K. Jayaweera (1988). Numerically stable algorithm for discrete-ordinate-
  method radiative transfer in multiple scattering and emitting layered media. Appl. Opt. 27, 2502–2509.
- Sykes, J. B. (1951). Approximate integration of the equation of transfer. MNRAS 111, 377–386.
- Szegő, G. (1975). Orthogonal Polynomials, 4th ed. AMS Colloquium Publications 23.
- Wiscombe, W. J. (1977). The delta-M method: rapid yet accurate radiative flux calculations for strongly asymmetric
  phase functions. J. Atmos. Sci. 34, 1408–1422.
