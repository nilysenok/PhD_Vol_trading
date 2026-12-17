# SAME-filter point-QLIKE composite: bounded adjoint derivation

Pure math/synthetic proof only, after OBJECTIVE_ALIGNMENT_AUDIT; existing842 quality/deep remains first. No data/source/fit/forecast/θ outputs read, no optimizer or HP/card. Frozen model files untouched. Toy imports only frozen pure parameter/forward/filter helpers; no source adapters/readers. Composite balanced51 targets is **not joint likelihood**, independent observations or actual prequential holdout performance.

## Criterion and clock: two meanings that must not be conflated

For predetermined mature training pairs (i,s,h,T), T<fitcut, J(θ)=Σ_a w_a ℓ(Y_a/μ_θ,a), w fixed before results. Filtering marks for a forecast uses only receipt/history before its s. Realised future personal key/date and Y may define the response/eligible training pair, **never** state inputs or forecast arrival weights. Runtime outer forecast uses exactly original cut-frozen θ/cut-location/π snapshot and original causal state-update policy. No target/date shift.

**Objective-only same-original-functional interpretation:** θ_cut and location_cut are fitted using past<fitcut; π_cut can likewise be a declared fitted nuisance estimated on that same prefix. Evaluate historical training forecast functions with these fitted parameters, including π_cut. This is lawful in-sample functional training, just as using θ_cut in old inner origins is not a claim that θ_cut was historically known then. It is not as-issued OOF/prequential performance. No query-future realised presence is supplied. Keeping original π_cut preserves the object when changing only θ estimation loss.

**Genuine as-issued/nested interpretation:** if the goal is to evaluate forecasts actually available at each old inner origin, their θ/location/π must follow that origin’s fitted snapshot/as-issued version. Replacing only π_cut by π_asof(s) changes the historical training functional; it must be declared, not silently called an objective-only contrast. It still does not make θ_cut replay an OOF test. This note does not choose a new estimator/schedule; the distinction resolves the earlier overly broad requirement to forbid every fitcut-trained π in training. Outside fitcut, original chronological constraints remain unchanged.

## Forecast seed and physical point-mean

Let the last known state be (m,P), decoded stationary variances V, transition φ, loading row H_i=(λ_i,0,…,1_i,…), and future civil distance n≥1. Put f=φ^n componentwise and a=H_i⊙f. SAME frozen physical forecast has
η_i,n=log μ_i,n=α_i+a′m+½a′Pa+½Σ_k H_ik² V_k(1−f_k²).
This integrates observation noise with its original −Rii/2 mean correction; no new measurement model.

For one composite score, **e=∂(wℓ)/∂logμ=w(1−Y/μ)**. Decoded-variable derivatives of η are:
- η_m=a, η_P=½aa′ (Frobenius/symmetric-matrix convention; a single stored off-diagonal coordinate gets twice its matrix seed).
- η_H=f⊙(m+Pa)+H⊙V⊙(1−f²).
- η_φ=nφ^(n−1)⊙H⊙(m+Pa−H⊙V⊙f).
- η_V=½H²⊙(1−f²), η_αi=1; direct η_R=0.
Only common g and private i state coordinates have direct point seeds, but reverse joint filtering transfers them through all past observed names/covariances. R still affects the score through posterior states and update derivatives. Chain decoded φ/V/H/α/R to canonical θ with the existing `decode_with_derivatives`, including V(φ) and common stationary variance fixed1; do not treat q/φ/V as independent canonical parameters.

For uncertain future key T, μ=Σ_d ω_d expη_d with weights independent of θ in this contrast, let γ_d=ω_d expη_d/μ. Replace each η_d seed by eγ_d and sum; **do not normalise by survival probability** or sum h daily RV. Keep the original h-th-key-strictly-after-origin law. If π were separately optimised, its derivative would be an additional declared nuisance estimator; not supplied here. The toy uses an exact finite positive mixture, not actual market/arrival values.

## Reverse filtered-state recipe: keep the Kalman Jacobian, remove only NLL score

Re-use forward tape with innovation ν, C=PH′, S=HC+R, W=S⁻¹, z=Wν, K=CW. Incoming b=∂J/∂m⁺, B=∂J/∂P⁺ includes accumulated point-forecast seeds injected at the exact issued posterior node. For each reverse measurement step:

v=K′b; νbar=v;
Sbar=sym(K′BK−sym(vz′));
Cbar=−2BK+bz′+H′Sbar;
g_α[ids]−=νbar;
g_H[ids]+=Sbar C′+Cbar′P−νbar m′;
g_R[ids,ids]+=Sbar+½diag(νbar);
b←b−H′νbar; B←sym(B+Cbar H).

Compared with frozen `innovation_adjoint.scores`, remove **z from νbar=z+v** and **½(W−zz′) from Sbar**. Do not remove z from the remaining Kalman derivatives. No innovation logdet/quadratic/Jacobian likelihood terms are added. Zero injected seeds produce identically zero score gradient — tested below. Use the same reverse civil-time transition: f=φ^Δ, gf=b⊙m_old+2Σ_j B_kj P_old,kj f_j; add g_V=diag(B)⊙(1−f²), g_φ=(gf−2V⊙f⊙diagB)⊙Δφ^(Δ−1); then b←f⊙b, B←diag(f)Bdiag(f). Initial stationary prior adds diag(B_initial) to g_V.

Multiple origin/h/name score seeds sum at their state nodes by linearity; they are not treated as independent likelihood contributions. Future forecast propagation has its own direct θ seeds above, distinct from reverse propagation through already observed past. A symbolic unchanged Gaussian prior, if chosen later, adds θ/τ² separately; no τ/score weights or optimiser policy are assigned here.

## Concrete bounded check and limits

`POINT_SCORE_ADJOINT_PURE.py` tests invented m=2 (12 canonical coordinates), irregular past receipt dates, missing/invalid/partial batches, two different named forecast tasks and finite future-time mixtures. Physical logmean seeds + NLL-free reverse derivative match central differences through the **same frozen forward filter**: max absolute discrepancy **2.13×10⁻¹¹**, test tolerance2×10⁻⁸ absolute/2×10⁻⁶ relative. Zero forecast seeds => exactly zero gradient. CHECK: `python3 -W error -m docs.plany.gibrid.research_strategy_20261217.POINT_SCORE_ADJOINT_PURE` PASS. First synthetic-only einsum contraction STOP preserved in `POINT_SCORE_PURE_STOP0.txt`; reshape contraction fixed before comparison, no scientific model change.

This proves the local derivative recipe on the finite invented fixture, not a production all-origin/h22 backend, independent-data gain or successful optimisation. Existing arrival tail certificates bound μ, **not automatically its θ derivatives**. Infinite-arrival score derivatives require justified exchange of derivative/sum and derivative-tail control; adaptive truncation length must not be naively differentiated as a model branch. Finite objective sublevel/prior bounds can aid uniform stability analysis, but no actual certificate/cost is claimed here. Shared θ composite is generally nonconvex and may remain weakly identified in latent noise/state directions.

Computational attainability and realistic gain remain UNKNOWN; correct derivative does not fix distribution misspecification, make estimator consistent in every task or guarantee2016→2018 transport. No more backend/optimizer/model variants are built by this bounded step; current842 evaluation proceeds unchanged.
