# Lean MODEL_ONLY ALL17-current-information bound, 2018 only

Preparation only; no actual inputs read. Reuse polished842 saved θ and STATE9 covariance, **not** raw observations/Y/quality/current marks. One optional root CLI after commit/review with exact existing FIT/FORECAST receipt SHA arguments. No new auth JSON/lock/optimizer/framework, predictions or counter. Current842 unchanged.

## Fixed calculation, deliberately loose

For each stored origin s/family D or J, read P9 for x_(s−1), propagate ONCE: Ppre=A P9 A′+Q. Compute hypothetical availability of **all17** current log-RV measurements: C=PpreH′, S=HC+R, Δ=C S⁻¹C′. Cholesky Gram computes Δ without inverse/jitter/clipping. Source cohorts/known bad rows are **not observed or guessed**; ALL17 is optimistic information, not actual delivery. Conditional true-Gaussian-law expected gain for any smaller observed set cannot exceed the full-information bound.

For name i, ρ=max(|φg|,|φi|), τ=Δgg+Δii≥‖Δ_{gi}‖₂. Return only
**U_i,h=½(λ_i²+1)τ ρ^(2h)**, h1/5/22.
It bounds½sup_(n≥h) H_i A^n Δ A^n′H_i′, hence the independent-random-personal-clock ex-ante expected model gain. No realised future date/arrival weight is used; at most one key per civil day gives n≥h. This trace/norm envelope can be VERY loose (even at zero loading/cancelling directions); **not** an estimate of actual gain, past loss, oracle improvement or empirical attainable capacity. Numerical routines are descriptive floating-point evaluation, not outward-rounded interval certificates. Source/legal LATE and model correctness remain assumptions.

Not computing μ, point forecasts, post-news means, stationary counterfactual scores, actual losses or a π-mixture. Reusing the norm envelope avoids a second arrival/tail implementation. Fixed θ; no reselecting a fit endpoint. D uses its saved diagonal θ; J exactly saved selected_theta, including equality if selected diagonal.

## Input whitelist and provenance

Fixed roots: `early_842_fit_polish1/FIT_RECEIPT.json`, `early_842_forecasts_polish1/FORECAST_RECEIPT.json`; root supplies both immutable SHA. Forecast receipt must bind that exact fit receipt. It names only the existing **T2019/2018** fit row `fits/<prefix_key>.json`, `civil/T2019_2018.npz`, and three `native/T2019_2018_{h}.npz`. All file hashes checked before numeric decoding. No other scopes/artifacts inspected.

Fit JSON numbers initially parse as strings; convert only prefix.location, result.diagonal.theta, result.selected_theta and the already-selected endpoint θ for equality. No NLL/gradient/quality field is interpreted or printed. Pure frozen `parameters.decode` recovers the same φ/H/Q/R. Civil NPZ finite whitelist: s,names,tag,block,prefix_key,cut,end,fitted,rules,state_covariance,source_clock. **Do not decode state_mean or forecasts**. Native NPZ only s,names,h,tag,block,prefix_key. Exact names/rule order/cut2018/prefix/civil-native origin joins are required. No tp/Y/RV/metric/source reads.

Output `late_model_bound_842_2018/`: exclusive RUN_INTENT, per_origin.csv, per51_summary.csv (102 rows:51tasks×2families), RECEIPT with input/output hashes and MODEL_ONLY flags. Per51 mean/max averages over **all saved native query origins**, not future-mature/quality-selected rows or a new M17 evaluation mask. No unseen targets are consulted to choose dates. Existing cohort assumptions/selection remain explicit; missing actual measurements could make the hypothetical information unattainable.

CHECK: `python3 -W error -m docs.plany.gibrid.research_strategy_20261217.LATE_MODEL_BOUND_TOY` PASS: invented17-name D/J, ALL17 reduction dominates a3-name subset,306 point/envelope comparisons, correct current propagation, default-deny. No actual θ/state data read. Source/forecast producers not called.

Root-only future CLI:
`python3 -W error -m docs.plany.gibrid.research_strategy_20261217.LATE_MODEL_BOUND_RUN --fit-receipt-sha <exact> --forecast-receipt-sha <exact> --model-root-authorized`

Receipt binding/schema is derived from existing run842_forecast/run842_fit code, not actual fit/state numeric inspection. If schema/cut/fitted domain differs, STOP and preserve intent; do not broaden inputs or fabricate parameters. Model-based optimistic gain is not a forecast variant/admission and cannot be advertised as achievable empirical benefit.
