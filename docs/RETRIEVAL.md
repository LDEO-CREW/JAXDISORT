# The retrieval of r_e(τ): design and methods

An optimal-estimation retrieval of cloud droplet effective-radius profiles r_e(τ) from multi-band, multi-angle
top-of-atmosphere reflectances, in an observing-system simulation (OSSE) on VOCALS-REx in-situ profiles. Code:
`JAXDISORT.retrieval_oe` and the modules it uses; `scripts/` runs it. Each section states what is done, the choices
that are not obvious with their reasons, and the numbers behind them.

## Observing system

- 9 bands: 0.55, 0.67, 0.86, 1.038, 1.24, 1.64, 2.13, 2.26, 3.7 µm, each with monochromatic optics at its centre.
- 32 views in the principal plane on the backscatter side (φ = π), at zenith angles from 18° to 76° (μ 0.95 to 0.25):
  both ends, and between them a golden-ratio sequence, irregular as multi-angle instruments are, which skips the
  zenith angles within 5° of backscatter (the glory). 32 is the most that 64 streams resolve. Operationally a pixel is
  rarely seen in the glory, and there the forward model is least accurate (Forward). The truth radiances add 8 views
  in the gaps (40 in all) for information-content work.
- μ0 = 0.9 for every scene. A Lambertian sea surface, albedo 0.06 in every band.

## Error model

S_ε = diag((k_rand ρ)² + floor²) + k_band² ρρᵀ ∘ [same band], with k_band = 2 %, k_rand = 0.5 %, floor 0.001 in
reflectance (`noise_model.band_calibrated`).

- The 2 % is a calibration (gain) error, common to every view of a band and independent between bands. A gain error
  does not average down over views. Under an independent 2 % error, 80 % of the 24-view gain in DOFS was averaging:
  one view measured 24 times gave 3.98 DOFS against 4.27 for the fan. With the error shared per band, repeating a
  view adds 0.03 DOFS, and what the fan adds is the angular pattern.
- Sensitivity, as median DOFS of the full system (24 views, 48 streams):

  | k_band (k_rand 0.5 %) | 1 % | 2 % | 3 % | 5 % |
  |---|---|---|---|---|
  | DOFS | 4.62 | 4.55 | 4.51 | 4.50 |

  | k_rand (k_band 2 %) | 0.25 % | 0.5 % | 1 % | 2 % |
  |---|---|---|---|---|
  | DOFS | 4.82 | 4.55 | 4.14 | 3.76 |

  k_rand is the consequential number. 0.5 % is OCI's goal for radiometric uncertainty excluding absolute calibration.
- Consequence: an error that differs from view to view (Fourier truncation, layering) must be small against 0.5 %,
  not 2 %.
- It is instrument error only, the OSSE's baseline. Forward-model error terms (3D effects, inhomogeneity, gases,
  streams) are a separate, labelled experiment.
- An alternative with a common term (3 % common + 1 % per band + 1 % per view + 0.5 %; `noise_model.three_level`) makes
  the bands 90 % correlated. It is not used, because it credits the retrieval with precise band ratios across
  detector technologies.
- **v_e.** The optics assume v_e = 0.029, the median over the 125 profiles of the v_e measured at each profile's top
  sample: a remote sensor's v_e signal (glory, cloudbow) comes from about the top optical depth.
  - Each CDP sample gives r_e = M₃/M₂ and v_e = M₄M₂/M₃² − 1 (Hansen and Travis 1974), with M_k = Σ N_bin r_bin^k over
    the size bins. The top values spread by 0.017 (1.48 MAD; 5th–95th percentile 0.013–0.078).
  - A mismatched truth uses 0.037, the median over profiles of the constant v_e that closes each profile's LWP. The
    truth's τ takes N_c r_e² for the second moment, which overstates M₂ by 1/C, with C = M₂/(M₀r_e²) =
    (1 − v_e)(1 − 2v_e) for a gamma distribution. So (2/3)∫r_e dτ · C = ∫LWC dz, and each profile's constant is
    v_e = (3 − √(1 + 8C))/4, with C the ratio of its in-situ ∫LWC dz to (2/3)∫r_e dτ.
- **The v_e error term** (Rodgers' parameter error): S_ε += σ_ve² K_ve K_veᵀ, σ_ve = 0.017 (1.48 MAD of cloud-top
  v_e), K_ve the difference between the reflectances with the v_e 0.046 and 0.029 tables divided by 0.017, computed
  once at the climatological adiabat with the pre-retrieved τ_bot. With 24 views at 48 streams:
  - A one-σ v_e change is worth χ² 190–550 under the instrument noise alone.
  - With the term, a right v_e retrieves as before and a wrong one (truth 0.037) loses half as much.
  - It also masks profile structure whose radiance signature resembles a v_e change. In one thin profile it lowered
    the two-point χ² from 20.8 to 13.4 and turned off the node insertion that took χ² to 0.5 without it.

## Forward

- Discrete ordinates by JAXDISORT's `jaxdisort` (the JAX port of PythonicDISORT): the reflectance π I / (μ0 I0) at the
  top along each view, by integration of the source function, with delta-M scaling and the Nakajima–Tanaka
  corrections. The TMS correction makes the single scattering exact, by the full phase function, whatever the number
  of Fourier modes; the IMS correction acts on the downward field and does not enter.
- **64 streams**, 32 Fourier modes in every band. The stream count is the largest forward-model error left.
  - Judged by the bias it puts into the answers, in posterior σ under the instrument-only S_ε: a median 0.26, at
    most 0.59 (below). The MODIS Collection 6 cloud tables use 64 streams too; benchmark calculations use 360–720
    (`LAYERING_AND_STREAMS.md`, section 4).
  - Against the truths (OSSE discipline), over the 125 profiles at the 32 views: a median 2.2 noise units (at most
    3.7), 0.07 % rms in radiance (a profile's worst point: a median 0.24 %, at most 0.62 %), each measurement within
    0.82 of its independent noise. It is largest in
    thin clouds, the non-absorbing bands and at scattering angles of 160–175°: multiple scattering near backscatter,
    which TMS does not correct.
  - Linearized, it biases the 12 test answers by a median 0.26 posterior σ (at most 0.59; 0.18 and 0.37 with 8 of the
    views), adding 3 % to the root-mean-square error next to the noise (16 % at 0.59σ). On an earlier 21-view set,
    48 streams gave 0.19 (0.79) and 96 streams 0.08 (0.17); with the 3 views within 3° of backscatter, 48 streams
    gave up to 3.1σ.
- With the TMS term above, 32 modes are within 0.003 noise units of 64 (24: 0.12; 16: 0.78; realistic states, 32
  views).
- **1536 phase-function moments** (projected with 4096 Gauss–Legendre nodes) feed TMS. The reconstructed phase
  function must be positive and converged at the largest size parameter, including the size distribution's tail: at
  0.55 µm and r_e 25 µm it is positive from about 768 moments and converged by about 1024.
- **The Mie table** (`optics_table`), per band: 181 r_e from 2 to 22 µm, modified-gamma size distribution at the
  assumed v_e.
  - One fixed radius quadrature of 4096 radii up to 3 r_e,max serves every r_e. A grid that moved with r_e turned
    Mie resonances into noise in the derivatives that was correlated with r_e.
  - Linear interpolation in r_e: the gradient is the table's slope.
- **Layering** (`layers`, `retrieval_oe.choose_layering`). The profile is continuous and DO needs homogeneous layers.
  - Every knot (node and base) is a layer edge. Between knots, edges lie at equal steps of ln(0.35 + 0.55τ), so each
    layer spans the same share of a depth-resolution width (Node selection), and each knot interval gets at least one
    layer. Of intervals due equal shares, which the candidates' even spacing makes common, the upper gets the odd layer.
    One layer count meeting ε = 0.1 on 110 retrieval states was 48 this way, against 65 with edges at
    τ_bot·u².
  - A layer carries the averages of ω and ωχ_ℓ over 2 Gauss points. The midpoint alone needed 1.3–2× the layers; 3
    points gained nothing.
  - The error estimate (4/3)‖S_ε^(-1/2)(y_L − y_2L)‖₂, every layer halved in y_2L, tracks the true error (ratio
    0.98–1.01, 5th–95th percentile). For a good fit it bounds the bias in posterior σ in every direction, to first
    order (|aᵀΔx|/σ_a ≤ ‖S_ε^(-1/2) δy‖₂). A poor fit adds the Jacobian's layering error times the residual (up to 4×
    the estimate at χ² 21–64), so each stage's answer is checked in full,
    (4/3)‖Ŝ^(1/2)(K_2ᵀS_ε⁻¹r_2 − KᵀS_ε⁻¹r)‖₂ ≤ ε (`layering_shift`).
  - **ε = 0.1** posterior σ: the bias adds at most 1 % to the error variance (0.5 % to the root-mean-square error).
    In radiance it is 0.002–0.04 % (spread over the 288 measurements, or in one), far below the 0.1–1 % that matters
    in operations, where 3D effects, inhomogeneity and gas assumptions dominate.
  - **The corrected forward** G(L) = F₆₄(L) + F₁₆(4L) − F₁₆(L): the 64-stream reflectances on L layers plus the
    layering correction of a 16-stream model, its reflectances on every layer halved twice less those on the L layers.
    Layering and stream errors separate: the 16-stream layering error is that of 64 streams to about 10 %, so G errs
    by about a sixth of F₆₄(L)'s layering error, at 1.2 times its cost per layer. It meets ε with half the 64-stream
    layers or fewer, for about half the work per call (`LAYERING_AND_STREAMS.md`, section 6). The error estimate and
    the checks apply to G unchanged.
  - Layer counts come from the ladder 8, 12, 16, 24, 32, 48, …, two interleaved doublings, so that every count's
    halving is on it and few shapes compile. Each LM run starts from the coarsest count (8, or the knot intervals if
    more), and while the error estimate exceeds ε it takes the count the estimate predicts for a second-order error.
    The run holds that layering, since the LM needs a smooth forward; while the error at its solution exceeds ε, the
    run goes on at the count the estimate predicts. A batched LM would group pixels by node and layer count.
- float64 throughout.

## State

- x = [ln r_e(s_1 … s_k), ln r_base, ln τ_bot]. The nodes sit at normalized depths s = τ/τ_bot, with s_1 = 0 (the top)
  and the base at s = 1. Retrieving τ_bot stretches the nodes with it, so they cannot cross the base.
- Between the knots r_e⁵ is linear in s: the adiabatic class. r_e³ grows linearly with height above the base and
  dτ ∝ r_e² dz, so r_e⁵ is linear in τ, and rescaling to s keeps the class. The same interpolant is inside the
  forward model and in every display.
- Bounds: r_e in [2, 22] µm (the table), τ_bot in [0.1, 60]; iterates are projected onto them.

## Prior

- The leave-one-flight-out VOCALS climatology (`vocals_io.vocals_climatology`): medians and 1.48 MAD of r_top, r_base
  and τ_bot, excluding the profile's own flight. Only profiles with τ_bot in [0.3, 60] are used; outside are
  segmentation artifacts, with τ_bot up to about 1600.
- The r_e block (nodes and base): the adiabatic mean from r_top to r_base, standard deviations linear in s from the top's
  to the base's, exponential correlation e^(−Δ/ℓ) over the separation Δ of two nodes in s or in resolution widths u
  (Node selection). τ_bot is independent and broad. The prior is mapped to the log state to first order.
- Tight where the measurement is blind. The radiances pin the top (averaging-kernel diagonal about 1) and τ_bot, and
  the base is about 80 % prior-determined.
- **ℓ sets how much structure the prior supplies**, from none to natural variability:
  - **two resolution widths** (the default): the longest ℓ that costs no resolved structure. The prior ties what the
    measurement cannot separate and leaves resolved structure nearly free (correlation 0.61 at one width, 0.37 at two),
    alike at every τ_bot;
  - none (ℓ = 0): the standard deviations alone;
  - natural variability: the in-situ deviations from the climatological adiabat are about stationary in s, with ℓ
    2.6–4.3 in s by class (over all classes 2.6, and 2.4–3.0 without any one flight) and a top–base correlation of
    about 0.8. ℓ = 4 in s.
  - In s, ℓ ties the top optical depths of a thick cloud to the top node (at τ_bot 40, τ 0–2 lie within 0.05), which
    blocks insertions there. In widths, the shallowest node greedy picks does not depend on τ_bot.
  - Campaigns on the 125 real profiles and the 44 C-shapes (Node selection), two noise draws each. Medians; the shift by
    noise is the rms difference in ln r_e between an answer and its noise-free one; the zigzags are the answers with two
    or more turns; A is the smallest averaging-kernel diagonal of the knots above the veiled core:

    | ℓ | shift by noise | zigzags | A | Ŵ₁, real, noisy | LWP error, real, noisy | Ŵ₁, C-shapes, noise-free | Ŵ₁, C-shapes, noisy |
    |---|---|---|---|---|---|---|---|
    | none | 0.030 | 27 % | 0.97 | 0.80 | 1.77 % | 0.10 | 0.50 |
    | ½ width | 0.031 | 26 % | 0.96 | 0.80 | 1.80 % | 0.13 | 0.51 |
    | 1 width | 0.029 | 22 % | 0.96 | 0.80 | 1.82 % | 0.16 | 0.50 |
    | **2 widths** | 0.027 | 18 % | 0.94 | 0.78 | 1.79 % | 0.17 | 0.47 |
    | 4 widths | 0.024 | 10 % | 0.93 | 0.74 | 1.68 % | 0.37 | 0.56 |
    | natural variability | 0.017 | 2 % | 0.81 | 0.65 | 1.48 % | 0.46 | 0.62 |

    - Under noise a longer ℓ is better on the real profiles, step by step (Ŵ₁, paired: 2 widths against 1, better in 66 %,
      p = 1e-4; 4 against 2, 66 %, p = 3e-5; natural variability against 2 widths, 62 %, p = 8e-4).
    - From 4 widths on, the prior smooths kinks: noise-free C-shapes are worse than at 2 widths (p = 0.008; natural
      variability p = 0.001), and with noise the LWP's σ covers fewer of their errors (within 2σ 82 % at 4 widths, 88 %
      at natural variability, 94 % at 2 widths).
    - Natural variability gives the best answers on the real profiles because it describes them: the prior to use where the
      population is trusted, at the price of kinks.
- **Uninformative** (`flat_prior`): σ 10 in the log state on the nodes and τ_bot, the climatology on r_base alone.
  - The radiances determine the knots above the veiled core and its interface (data-only σ 0.25–0.9 µm, against the
    climatology's 1.3–3.1), but not r_base where τ_bot ≥ 10 (6–35 µm).
  - The LWP's σ is then the climatological prior's within 15 % on 10 of the 12 test profiles; on the other two the
    prior's correlation narrows it 1.5–2×.
  - Greedy scores against the uncorrelated climatology: under a flat prior every node is data-determined.

## Estimation

- The MAP state by Levenberg–Marquardt on J = ½χ² + ½‖x − x_a‖²_(S_a⁻¹).
  - A step is accepted only if it lowers J. Plain Gauss–Newton oscillated around the flat minimum of noise-free
    retrievals.
  - A rejected step doubles the damping, then quadruples it, and so on. An accepted step eases it by Nielsen's
    gain-ratio rule.
- Stops: no step lowers J; J falls by less than 1 %; the step is below 2e-3 relative; 12 iterations. Each retrieval
  then continues to a tight stop, so that results do not depend on where the optimizer stopped: the Newton decrement
  √(gᵀH⁻¹g), the distance to the minimum of the quadratic model in posterior σ, at most ε/3 = 0.033 (or 50
  iterations: one profile, 92, needs 31, along a valley where J has almost no curvature and Gauss–Newton steps are
  short).
- **τ_bot pre-retrieval.** With r_e pinned to the climatological adiabat (σ 0.1 µm), 4 damped iterations estimate
  τ_bot, which sets where the retrieval starts. Started from the climatological τ_bot, 3 of 125 profiles fell into
  wrong minima.
- **Two-point first pass.** The adiabatic retrieval of [r_top, r_base, τ_bot] comes first. Its solution is where the
  nodes are selected and where the multi-point retrieval starts. It is a linearization point and a first guess, never
  a prior, so the measurement enters each retrieval once.
- **Curvature penalty** (kink smoothing; `curvature_lambda`, off).
  - Its form is ½λ‖W^(1/2) L₂ u / ū‖², with u = r_e⁵ at the knots, L₂ their second divided differences and W the
    intervals' weights.
  - It vanishes on every adiabat, whatever r_top, r_base and τ_bot; no quadratic penalty in ln r_e can have the
    whole adiabatic class as its null space.
  - It stays off until a retrieval needs it (a spurious kink).

## Node selection

The hybrid: a residual test at the two-point solution decides whether nodes are added; greedy decides where, above the
veiled core; the core gets fixed knots. With noise its answers do not differ significantly from those of greedy alone,
which always retrieves on greedy's nodes (Evidence for the hybrid): the test buys parsimony, the adiabat standing where
the measurement does not reject it, and fewer zigzags.

- **Depth resolution.** Structure is resolved on the scale w(τ) = 0.35 + 0.55τ, the half-mass width (the depth range of
  the middle half of the row's absolute mass) of the averaging-kernel rows in thick clouds (τ_bot ≥ 7). Refitted with
  32 views and 64 streams it is 0.36 + 0.58τ on 11 profiles, and 0.31–0.37 + (0.53–0.60)τ with the prior's correlation
  length 0.5 or 0.05 in s and τ_bot fixed or retrieved. Both terms follow from the transport:
  - 0.35 is the single-scattering layer: a view's kernel falls as e^(−τ(1/μ0 + 1/μ)), whose middle half spans
    ln 3 / (1/μ0 + 1/μ) = 0.22–0.51 over the views (median 0.41);
  - 0.55τ: multiple scattering spreads light vertically in proportion to how far it has drifted (a spread σ ≈ 2.5 at a
    drift of 5, an interquartile range of 0.67τ; Davis et al. 2021, section 2d; the kernels give w/τ = 0.69 at τ ≈ 4),
    and exponential kernels, single-scattering and diffusive alike, are scale-invariant, so that at depth the resolution
    is uniform in ln τ (Bertero et al. 1982).
  u(τ) = ln(0.35 + 0.55τ) / 0.55 counts resolution widths from the top.
- **The veiled core.** Below τ_I = 1/(1 − g) light has lost its direction. Its memory of it decays as gᴺ over N
  scatterings, and the mean drift (1 − g^(N+1)) / (1 − g) reaches 1 − g/e ≈ 0.69 transport depths (1 − g)τ after the
  e-folding −1/ln g scatterings and 1 in the limit (Davis et al. 2021, section 2c; Forster et al. 2021 place the core
  at an optical distance of about 5). With g of the 0.55 µm band at the cloud-top r_e, τ_I is 6.4–7.8 over the VOCALS
  cloud tops; absorbing bands lose their view sooner.
  - In the core every view responds alike; only the absorbing bands, through their diffusion lengths (8–74 optical
    depths at 1.038–1.64 µm; Davis et al. 2021, eq. 17), weigh r_e there, as averages.
  - The core hides where structure is, not that it is. The amplitude needed to place a bump within ±1 τ grows e-fold
    every 0.8–1.7 τ (0.010, 0.045, 0.074, 0.42 and 3.5 ln r_e·τ at τ 0, 1.2, 1.9, 4.1 and 7.7, one thick profile): the
    reach grows with the logarithm of the signal.
- **The pool.** At the two-point solution: its knots, the candidates, the core's knots and the base, with one
  forward-mode Jacobian (one tangent per node). Inserting a knot on an r_e⁵-linear segment leaves the profile unchanged,
  so the Jacobian of the retrieval on any subset of the pool is the pool's times a matrix (`reduced_jacobian`): grids
  are compared without further solves.
- **The candidates**: the lattice u(0) + k/2, k ≥ 1 (two per width), down to a step above τ_I, so that no two
  knots lie within half a width. **The core's knots**: τ_I and, below it, one per width down to one width above the
  base; none where τ_I lies within a width of the base (τ_bot ≲ 15).
- **Whether.** The test fires if either holds:
  - χ² exceeds the 95th percentile of χ² with m − 3 degrees of freedom. For noise-free measurements the threshold is
    that percentile less m − 3, the excess at which noise would fail the test half the time;
  - the best single insertion is predicted to lower χ² by at least 2 (Akaike). The prediction is one linearized MAP
    step with the refit's own prior; prior-free predictions over-promised the realized drop 2–15×.
  - It is liberal by design. Under noise alone a single insertion's predicted drop follows χ² with one degree of
    freedom, which exceeds 2 with probability 0.16; the best of the candidates did in a median 16–23 % of draws (3–30 %
    by profile). A miss costs more than a false alarm: on the noisy C-shapes the two-point answers' LWP σ covers the
    error within 2σ in 32 % (median |z| 3.7), the final answers' in 93–98 %. The 9 of 71 noisy answers that fired
    where the noise-free run did not were better than the two-point answers they replaced in 5 (Ŵ₁).
  - Forward-model error fires it too: with the 256-stream truths it fired on 3 of the 12 test profiles where truths at
    the retrieval's own stream count did not.
- **Where.** From the top, greedy adds the candidate that most raises the DOFS of the retrieval on the resulting
  grid, while the gain is at least 0.5 (the measurement then supplies at least half the new degree of freedom); then the
  core's knots are added. With none, the two-point retrieval stands. Scoring the grid that the retrieval would use makes
  the choice insensitive to how densely the pool samples a region.
  - The threshold, on the campaigns of the section Prior, at ℓ two widths. Higher ones lose kinks: at 0.6 the noise-free
    C-shapes are worse in 8 of the 9 that change (Ŵ₁ p = 0.011; with noise p = 0.06), at 0.7 their median Ŵ₁ is 0.40
    against 0.17. At 0.4 next to nothing changes; 0.3 adds zigzags (24 against 18 % of the noisy real answers) and
    improves nothing. The real profiles' Ŵ₁ and LWP do not depend on it (0.3–0.7, all p > 0.08).
  - The number of nodes needs no cap: down to a threshold of 0.1 and under every prior, greedy chose at most 7.
- **Evidence for the pool** (per state an ⅛-width pool, of which every pool compared is an exact subset; 24 real
  profiles; 44 kinked C-shapes and 3 adiabats, their truths at the retrieval's own streams; noise-free unless noted):
  - two candidates per width come within 0.1 DOFS of eight (median 0.00); candidates inside the top width (τ 0.05, 0.1
    and 0.2) were never needed;
  - under every prior, at most one node is chosen past τ_I; uncorrelated, it lands at 7.5–8.0, at the interface;
  - the core's knots are 0.6–0.75 (the interface), 0.45–0.64 and 0.32–0.41 data-determined: the veil sets in
    gradually. At half a width the added knots are 0.2–0.3 data-determined and add at most 0.04 DOFS;
  - a candidate within a step of τ_I paired with it in 4 of the 11 thick real profiles (0.1–0.2 widths apart), a knot
    that moved no answer by more than 0.1 in Ŵ₁;
  - greedy starts from the top, not from the interface: forced first, the interface left a single knot above it in
    thick clouds, which missed kinks at τ 2–4 (thick C-shapes: Ŵ₁ 0.30 against 0.07);
  - against the earlier pool (two per width from one width down, τ 0.05, 0.1 and 0.2, no core knots), both with ℓ one
    width: real profiles equal (Ŵ₁ ratio 1.00, p = 0.14), C-shapes improve in 16 of the 17 that differ (Ŵ₁ 0.16
    against 0.24, p = 0.001; the thick ones 0.07 against 0.11);
  - the whole change (this pool, the core's knots, ℓ one width) against the earlier method (ℓ 0.5 in s): real
    profiles tie (Ŵ₁ ratio 1.01, p = 0.7; LWP error 0.58 against 0.64 %), C-shapes improve (Ŵ₁ 0.16 against 0.33,
    p = 0.008; the thick ones 0.07 against 0.18). With noise (one draw): real profiles tie (ratio 1.01, p = 0.18),
    C-shapes improve (0.42 against 0.61, p = 0.002) and move less under the noise (|ΔŴ₁| 0.37 against 0.43,
    p = 0.007), and the LWP's posterior σ covers its error as often or more (within 2σ: 85 against 77 % of the real
    answers, 98 against 93 % of the C-shapes);
  - where the radiances do not reach, the core's knots and the weaker correlation widen the LWP's σ: in the noisy
    answer of one τ_bot-44 profile, 7.7 against 3.6 %, with an error of −8.5 against −1.6 %;
  - the test's decision never depends on the pool's density, nor its false-alarm rate on the number of candidates.
- **Evidence for the hybrid** (kinked C-shaped truths, adiabatic nulls and 24 real profiles):
  - against greedy alone, on this pool (one noise draw): with noise they tie (Ŵ₁ p = 0.46, LWP p = 0.47); greedy alone
    zigzags more (0.35 against 0.24 of the answers, on real profiles 0.54 against 0.25) on 0.6 more nodes. Noise-free,
    greedy alone recovers the weak C-shapes the test passes over, as noise would hide them (better in 7 of 7,
    p = 0.018), and spoils thick real profiles where the test keeps the adiabat (in one Ŵ₁ 5.6 against 0.23, LWP
    error −14 %);
  - on the earlier pool and forward model, two noise draws each:
    - residual placement and greedy placement tie in Ŵ₁ everywhere (all p > 0.16);
    - the hybrid ties both (no significant difference in Ŵ₁), runs the multi-point retrieval as often as the residual
      rule does (on 92–96 % of the C-shapes), and zigzags less than greedy alone (0.21 against 0.35);
    - a stricter test (a look-elsewhere threshold) missed large C-shapes;
    - shifting the prior mean by ±1σ (about the 75th percentile of the real prior-mean errors) never changed the
      test's decision (0 of 84 runs). Greedy's nodes moved, and −1σ hurt every method; there the hybrid beat residual
      placement (Ŵ₁ ratio 0.80, p = 0.018) and equalled greedy.
- Greedy's meshes follow the information content: 2–4 nodes with the top, more in thick clouds (mostly 2 at τ_bot below
  4, 4 at 15 and above), the deepest at a median 0.28 τ_bot. On the earlier pool they represented the truth 2–3× worse
  than the best mesh with the same number of nodes, yet retrieved it better, because their nodes go where the data pin
  the values.
- **No re-meshing.** Re-selecting nodes at the multi-point solution and retrieving again moved C-shape retrievals by
  a median 7–9 posterior σ, reached a fixed point within 3 passes in only 4–7 of 32, improved Ŵ₁ in about half of
  them (median ratio 0.89 noise-free, 2.15 noisy) and cost 0.5–0.6 of the pipeline per pass. Greedy linearized at the
  truth retrieved no better (1.05–1.11): the selection is nonlinear in the state, but re-meshing does not turn that
  into better retrievals.

## Posterior and metrics

- Rodgers' posterior: Ŝ, the averaging kernels A, DOFS = tr A, SIC = ½ log₂ |S_a|/|Ŝ| (bits), and each element's
  data fraction 1 − Ŝ_ii/S_a,ii. DOFS counts constrained directions, SIC how sharply they are constrained; report
  both.
- **Ŵ₁**, the profile-shape error. The 1-Wasserstein distance between r_e-mass densities p(τ) ∝ r_e(τ) over absolute
  optical depth, on [0, the larger τ_bot], so that a τ_bot error counts; ×100/τ_bot of the truth.
  - It compares integrated distributions, so a smooth retrieval is not penalized for the in-situ jaggedness that no
    retrieval should chase.
  - Magnitude is left to the LWP.
- **LWP** = (2/3)∫r_e dτ, integrated exactly on the r_e⁵-linear segments (Q_ext = 2).
  - Against the in-situ ∫LWC dz, its bias splits into skill (against (2/3)∫r_e dτ of the truth) and the bookkeeping of
    Q_ext and the droplet width.
  - The width factor of a constant v_e, C = (1 − v_e)(1 − 2v_e), corrects the latter to first order; each profile's
    own C makes its truth close exactly.
- **The best-fit adiabat**: the adiabat closest to the truth in W1, with the true τ_bot. This is the floor of the adiabatic
  class given the true τ_bot.
- **Mahalanobis distance** of the truth in the posterior. An estimate whose closest adiabat lies outside the 95 %
  posterior ellipsoid is significantly non-adiabatic.

## OSSE discipline

- **Truth radiances**: discrete ordinates through each in-situ profile, every sample a knot, at 64 streams and 32
  Fourier modes uncorrected, from the depth-resolution layering (Forward) with every layer halved until the error
  estimate of the coarser of the last two layerings is at most 0.01; plus the stream correction, the reflectances at
  256 streams and 96 Fourier modes less those at 64 and 32, at the start layering; plus, where 256 streams still
  truncate the phase function (truncation fraction above 1e-6), the reflectances at 512 or 1024 streams less those at
  256, on 4 layers (`generate_osse_radiances.py`). They are computed once.
  - The truths do not share the retrieval's stream count, or the OSSE would hide its largest forward-model error.
  - Their own errors are negligible against the retrieval's 64-stream error (a median 2.2 noise units): composing the
    stream correction at the start layering errs by at most 0.0012 noise units (computed directly at 256 streams and the
    converged layering on three profiles; `PORT_NOTES.md` on a fourth), its resolved part on 4 layers by at most 0.0003.
- **Signature gating.** A cache records the fingerprint of everything that defines what its radiances mean
  (`osse_config.signature`), and a run refuses a cache made under another. How accurately they were computed is an
  accuracy tag, not part of the fingerprint.
- **Leak-free priors.** Priors and first guesses see only leave-one-flight-out statistics. The truth enters only as
  the definition of the synthetic world.
- **Resumable runs.** Each stage is written atomically and keyed on everything it depends on; a stage written under
  another configuration is recomputed. Each LM run checkpoints every iteration; an interrupted and resumed run equals an
  uninterrupted one bit for bit.

## Campaigns

`scripts/retrieval_campaign.py` retrieves many profiles in one run; by default the 125 of VOCALS-REx. Run it on
a GPU: they take 4 minutes on one A100, against 110 with a process per profile on 16 hardware threads.

- **The forward is batched, not the optimizer.** Each profile runs the retrieval unchanged in a thread. Its forward
  evaluations (reflectances, Jacobians, pool Jacobian) join those of the other profiles in batched calls. Profiles
  therefore keep their own node counts, layer counts, damping and stopping; an LM batched over pixels would pad or group
  them and iterate as long as the slowest.
- **The unit of work is one band of one profile**: its reflectances, or three columns of its Jacobian (those of the
  two-point state; larger Jacobians, the pool's included, are several units). Bands are independent, so nothing is lost by
  splitting, and profiles and bands mix freely.
- **A call's shape depends on the layer count only.** The knots are padded to 24 below the base, where no layer reaches,
  so units on different grids share a call, and a campaign compiles about a dozen functions.
- **A call holds a fixed number of layers in all** (576 on a GPU: 72 units on 8 layers, 24 on 24), which bounds its
  memory and time whatever the layer count. It takes the waiting units of the layer count with the most of them and does
  not wait for more; the places left are padded.
- Without a GPU the same units go one per call to as many threads as there are cores.
- The answers equal those of one process per profile on CPUs to a median 4e-9 in ln x; the exceptions and the timings are
  in `PORT_NOTES.md`, *Campaigns*.

## Open questions

- The information-content methodology: the linearization point, the prior and the mesh are entangled.
- The error budget of operations (3D effects, inhomogeneity, gases, calibration), above all how its terms correlate
  between views: that, more than their size, decides whether the 64-stream error matters (`PORT_NOTES.md`, *Streams,
  Fourier modes and views*). The insertion test inherits it: forward-model error left out of S_ε fires it (Node
  selection).
