# SAME-process derivative-tail certificate: finite pointwise bound, not a new backend

Bounded math/pure continuation only. Frozen842 source/filter/forecast/quality unchanged; no actual study data/θ/outputs, optimizer, HP or fit. The point-score adjoint already passed a tiny canonical-coordinate FD check. This note addresses its previously explicit missing derivative-tail argument, not a new forecast variant or empirical gain.

## 1. Canonical power derivative is uniformly bounded in future integer time

For x=|φ|<1 and integer n≥1, AM–GM on 1,x²,…,x^{2(n−1)} gives
n x^{n−1} ≤ Σ_{k=0}^{n−1} x^{2k}.
Consequently **n(1−x²)x^{n−1} ≤ 1−x^{2n} ≤1**. The x=0/n=1 endpoint uses the derivative of φ^1, not a singular power expression. Thus for κ=atanhφ,
|∂κ φ^n|=n(1−φ²)|φ|^{n−1}≤1,
and the same bound holds for ∂κ φ^{2n}. Negative φ is allowed because n is integer. The exact maximum for n>1 occurs at x²=(n−1)/(n+1); it is below1. No bound of this form is claimed for arbitrary noninteger/calendar-relabelled powers.

For the frozen canonical law: common stationary V_g=1 has derivative0; private V_i=q_i/(1−φ_i²) obeys **∂κ_i V_i=2φ_iV_i**, and ∂ρ_iV_i=V_i for ρ_i=log q_i. Near-unit φ therefore does not cause an n-dependent derivative blow-up; V_i itself and past-state sensitivity may still be large.

## 2. A concrete bound for each structured point log-mean

Let j=i+1 denote private coordinate, λ=λ_i, f_g=φ_g^n,f_i=φ_i^n. From the last known issued posterior (m,P):
η_n=α_i+λf_gm_g+f_im_i+½λ²[f_g²Pgg+Vg(1−f_g²)]
     +λf_gf_iPgi+½[f_i²Pii+Vi(1−f_i²)].

With **state held fixed**, valid day-independent canonical direct bounds |∂η_n/∂θ_r|≤Bdirect_r are:
- α_i:1; λ_i: |m_g|+|λ|(|Pgg|+Vg)+|Pgi|.
- κ_g: |λm_g|+½λ²(|Pgg|+Vg)+|λPgi|.
- κ_i: |m_i|+½(|Pii|+Vi)+|λPgi|+|φ_i|Vi.
- ρ_i:½Vi. Other direct private-name coordinates and measurement-Cholesky coordinates:0.

These are conservative triangle bounds, not a claim that the maxima occur on one common day. They use the power lemma separately on squared and cross products, retaining the ∂κVi contribution. They do **not** bound the full estimator gradient if filtering states change with θ.

For each canonical coordinate r, let m_r=∂θ_rm and P_r=∂θ_rP be the derivative of the **entire already observed past filter** at that exact issued origin. A sufficient full-chain bound is
**B_r=Bdirect_r+|λ||m_r,g|+|m_r,i|+½λ²|P_r,gg|+|λ||P_r,gi|+½|P_r,ii|.**
This is the missing past-state term. It covers remote names/measurement R through posterior sensitivities even when their direct bound is0. Equivalent propagation of bounded forecast seeds through a bounded past-filter Jacobian is possible; ignoring that Jacobian is not. For a finite fixed observation tape and positive-definite innovation matrices, these derivatives exist locally. No universal small B over arbitrary θ, near-singular measurement laws or unbounded datasets follows from the power lemma.

Direct state-seed bounds are also finite: |η_mg|≤|λ|, |η_mi|≤1; |η_Pgg|≤λ²/2, |η_Pii|≤1/2, |η_Pgi(unique symmetric coordinate)|≤|λ|. These can be used when composing the NLL-free reverse filter instead of storing full forward sensitivities. The toy below uses the existing frozen forward sensitivities only to test the full-chain bound, not to optimise anything.

## 3. Tail mean and derivative certificates

For one fixed origin/name/h, μ=Σ_d ω_d expη_d. Arrival weights ω_d≥0 are θ-independent under the objective-only contrast (the original cut-fitted π nuisance is fixed during θ differentiation). No realised future-key facts enter them. Let p_D=Σ_{d>D}ω_d, and let **M** bound expη_d for every future d, e.g. the existing frozen `log_mean_sup` exponentiated in real arithmetic. Then
0≤R_D=μ−μ_D≤M p_D=ε0,
**|∂θ_r R_D|≤M B_r p_D=εr.**

The derivative/sum exchange is justified on a sufficiently small compact neighbourhood of a fixed stable θ: decoded parameters and the finite past-filter Jacobian remain bounded, and the same type of M/B bound dominates each derivative by a constant×ω_d. A pointwise numerical derivative bound alone is not the theorem of exchange. If π were optimised with θ, derivative ω_d terms would be additional; this certificate deliberately does not cover them. Model/branch selection is also not differentiated as a smooth parameter.

This completes a **conditional real-arithmetic certificate** including the past-state chain. Production still needs reliable upper enclosures for M,B,p_D and numerical summation/derivative errors. Rounded sensitivity values with unknown error are not automatically certified upper bounds. Large/overflowing bounds may be mathematically finite but computationally unusable; use a declared log-domain bound or STOP, not a floor/renormalisation. Existing μ-tail checks alone remain insufficient if B/sensitivity bounds were never supplied.

## 4. Turn the tail bound into a proper-score gradient bound

Write A=μ_D>0 and g=∂θ_r μ_D. Then
|∂θ_r logμ−g/A| ≤ εr/A+|g|ε0/A².
For ℓ(Y/μ)=Y/μ+lnμ−lnY−1 and the partial-score derivative (1/A−Y/A²)g:
**|∂θ_rℓ(μ)−∂θ_rℓ(A)| ≤ (1/A+Y/A²)εr+|g|(1/A²+2Y/A³)ε0.**

This follows from μ≥A, |1/μ−Y/μ²|≤1/A+Y/A² and the derivative of that factor. Multiply by fixed nonnegative composite weights and sum deterministic error bounds across terms; this is not an independence or significance argument. If A=0 (no target-arrival mass yet), the log/score certificate is undefined: integrate further or STOP. A prior gradient, if later declared, has no arrival tail and is added separately. No statistical tolerance/HP is selected here.

## 5. One bounded invented-only check

`POINT_SCORE_TAIL_PURE.py`:48 power cases, including exact maximizing x, negative/extreme φ via three tiny two-name filters, up to float nextafter(1,0);12 canonical full-filter state sensitivity bounds;9 score-tail checks with fixed geometric weights. The test uses200 finite positive mixture terms to verify the inequalities; it does not pretend those finite terms are an exact infinite-arrival oracle. Its remaining geometric mass is analytically controlled by the same bound. No numerical study inputs are used. CHECK:
`python3 -W error -m docs.plany.gibrid.research_strategy_20261217.POINT_SCORE_TAIL_PURE` — PASS.

**Result:** future integer-day growth is controlled in canonical coordinates; the full-chain bound is explicit once past sensitivities are enclosed. This removes a mathematical gap in principle, not the need to implement/verify numerical enclosures or evaluate computational cost. Realistic gain/capacity and successful optimisation remain UNKNOWN. Stop after this bounded result; current842 quality/deep remains the priority.
