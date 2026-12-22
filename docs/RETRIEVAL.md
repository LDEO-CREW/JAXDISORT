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
  to the base's, exponential correlation with length ℓ = 0.5 in s. τ_bot is independent and broad. The prior is mapped
  to the log state to first order.
- Tight where the measurement is blind. The radiances pin the top (averaging-kernel diagonal about 1) and τ_bot, and
  the base is about 80 % prior-determined.
- ℓ = 0.5 gives a top–base correlation of 0.14, against 0.84 in the in-situ profiles. The coupling is weak on purpose,
  so that the collapse of information with depth shows instead of being filled in by the prior.

## Estimation

- The MAP state by Levenberg–Marquardt on J = ½χ² + ½‖x − x_a‖²_(S_a⁻¹).
  - A step is accepted only if it lowers J. Plain Gauss–Newton oscillated around the flat minimum of noise-free
    retrievals.
  - A rejected step doubles the damping, then quadruples it, and so on. An accepted step eases it by Nielsen's
    gain-ratio rule.
- Stops: no step lowers J; J falls by less than 1 %; the step is below 2e-3 relative; 12 iterations. Each retrieval
  then continues to a tight stop, so that results do not depend on where the optimizer stopped: the Newton decrement
  √(gᵀH⁻¹g), the distance to the minimum of the quadratic model in posterior σ, at most ε/3 = 0.033 (or 20
  iterations).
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

The hybrid: a residual test at the two-point solution decides whether nodes are added, greedy decides where.

- **The pool.** At the two-point solution: its knots, the candidates and the base, with one forward-mode Jacobian (one
  tangent per node). Inserting a knot on an r_e⁵-linear segment leaves the profile unchanged, so the Jacobian of the
  retrieval on any subset of the pool is the pool's times a matrix (`reduced_jacobian`): grids are compared without
  further solves.
- **The candidates** (their construction is open):
  - two per width of depth resolution w(τ) = 0.35 + 0.55τ, the half-mass width (the depth range of the middle half of
    the row's absolute mass) of the averaging-kernel rows in thick clouds (τ_bot ≥ 7), from one width below the top
    down to 0.98 τ_bot. The fit is robust: refitted with 32 views and 64 streams it is 0.36 + 0.58τ on 11 profiles,
    and 0.31–0.37 + (0.53–0.60)τ with the prior's correlation length 0.5 or 0.05 and τ_bot fixed or retrieved;
  - τ 0.05, 0.1 and 0.2, for sharp features at the top (entrainment).
- **Whether.** The test fires if either holds:
  - χ² exceeds the 95th percentile of χ² with m − 3 degrees of freedom. For noise-free measurements the threshold is
    that percentile less m − 3, the excess at which noise would fail the test half the time;
  - the best single insertion is predicted to lower χ² by at least 2 (Akaike). The prediction is one linearized MAP
    step with the refit's own prior; prior-free predictions over-promised the realized drop 2–15×.
  - Forward-model error fires it too: with the 256-stream truths it fired on 3 of the 12 test profiles where truths at
    the retrieval's own stream count did not.
- **Where.** From the top, greedy adds the candidate that most raises the DOFS of the retrieval on the resulting
  grid, while the gain is at least 0.5 (the measurement then supplies at least half the new degree of freedom), up to
  8 nodes. With none, the two-point retrieval stands. Scoring the grid that the retrieval would use makes the choice
  insensitive to how densely the pool samples a region.
- **Evidence** (kinked C-shaped truths, adiabatic nulls and 24 real profiles, two noise draws each):
  - residual placement and greedy placement tie in Ŵ₁ everywhere (all p > 0.16);
  - the hybrid ties both, runs the multi-point retrieval as often as the residual rule does (on 92–96 % of the
    C-shapes), and zigzags less than greedy alone (0.21 against 0.35);
  - a stricter test (a look-elsewhere threshold) missed large C-shapes;
  - shifting the prior mean by ±1σ (about the 75th percentile of the real prior-mean errors) never changed the test's
    decision (0 of 84 runs). Greedy's nodes moved, and −1σ hurt every method; there the hybrid beat residual
    placement (Ŵ₁ ratio 0.80, p = 0.018) and equalled greedy.
- Greedy's meshes follow the information content: 2–8 nodes, more in thin clouds, spanning about the top 35–40 % of the
  cloud. They represent the truth 2–3× worse than the best mesh with the same number of nodes, yet retrieve it better,
  because their nodes go where the data pin the values.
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

`scripts/retrieval_campaign.py` retrieves many profiles in one run; by default the 125 of VOCALS-REx.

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

- How to construct the candidate pool, and with it the layer placement: both rest on the depth resolution w(τ).
- The information-content methodology: the linearization point, the prior and the mesh are entangled.
- ℓ. The in-situ top–base coupling (0.84) is far above the prior's (0.14). ℓ in normalized depth also ties the top
  optical depth of thick clouds tightly to the top node, which blocks insertions there.
- The error budget of operations (3D effects, inhomogeneity, gases, calibration), above all how its terms correlate
  between views: that, more than their size, decides whether the 64-stream error matters (`PORT_NOTES.md`, *Streams,
  Fourier modes and views*).
