# Known current RV at common LATE time: model-based information budget

Targeted theory/pure check only. No actual source/θ/state/forecast/Y/quality read, new variant, HP, fit or saved forecast. Existing842 **STATE9/HELD9 forecasts remain immutable**. A possible future common-LATE experiment is a different explicitly registered information update, not a renaming of842 as already using current RV. Legal source/decision-time scope is reviewed separately; the mathematics does not create that admission.

## Same target and the required current-day propagation

Let origin=s and target T_h>s be the original h-th future personal key. At STATE9 the last processed latent date is s−1, with posterior (m9,P9). Before conditioning on a current-day mark, propagate **once** to latent x_s:
m0=A m9, P0=A P9 A′+Q, A=diagφ.
Suppose an already available current log-RV vector Z_O is observed at the common late decision. Under the frozen correctly specified Gaussian lognormal law, fixed observed set/ignorable quality, S=H_O P0 H_O′+R_O and C=P0H_O′. Then
D=P0−P1=C S⁻¹C′≽0, m1=m0+CS⁻¹ν, and δm=m1−m0 | I0 ~ N(0,D).
θ/π are unchanged; there is a state update, not refitting or use of future target labels.

For fixed future civil target day d>s, put n=d−s≥1, F=A^n and g=H_iF. HELD9→d uses n+1 transitions from x_(s−1); pre-current→d uses n from x_s. They are **the same baseline mean by the semigroup law**. Updating x_s and still using n+1 would shift the target incorrectly. No need to observe future current-bar presence to select an offset, no relabel h, no current RV used as the h≥1 target.

## Fixed future day: the proposed identity is exact under the law

Physical RV means before/after Z are μ0,d and μ1,d. Future process/observation innovations cancel from their log ratio because both means integrate the same future law:
**ln(μ1,d/μ0,d)=gδm−½gDg′.**
Thus E[μ1,d/μ0,d | I0]=1. For QLIKE the ex-ante Bayes information gain is
**E[ℓ(Y_d/μ0,d)−ℓ(Y_d/μ1,d)|I0] = E ln(μ0,d/μ1,d)=½H_iF(P0−P1)F′H_i′.**
This is the expectation over the as-yet-unseen current mark as well as future Y, conditional on the pre-mark information/observed-set premise. It is not necessarily the gain on one realised target or realised mark. Given a particular current Z, the model-conditional expected benefit of switching the action equals QLIKE(μ1,d/μ0,d), potentially much larger/smaller than½gDg′. Max-variance bounds below concern **ex-ante expected gain**, not a pathwise cap on realised corrections/losses.

The formula quantifies information from resolving part of current-state uncertainty, not predictability of new future shocks. Future innovations and future measurement noise remain. With fixed plug-in θ it is a model-conditional calculation; a correct-law theorem does not establish true-world model correctness, parameter certainty or empirical benefit.

## Random personal T: mixture bound, not the same equality

Assume the original independent-clock working law: ω_n=P(T_h=s+n|I0) does not depend on the latent RV process/current mark after conditioning on the fixed clock information, and is the **same** before/after this mark update. If key arrival/quality is informative about risk or the update changes the target weights, this derivation does not apply without a joint clock/state law.

Let μ0=Σ_nω_n μ0,n, p_n=ω_n μ0,n/μ0 and v_n=g_nDg_n′. These **forecast-mass tilted weights p_n**, not plain arrival probabilitiesω_n, sum to1. Then
μ1/μ0=Σ_n p_n exp(g_nδm−v_n/2).
Using first Jensen on −ln and then concavity of ln (lnΣpX≥Σp lnX),
**0 ≤ G=E[−ln(μ1/μ0)|I0] ≤ ½Σ_n p_n v_n ≤ ½sup_{n:ω_n>0}v_n.**
Equality to½v holds for a deterministic target day, or when the component log ratios coincide almost surely. It generally fails for a mixture of different propagation distances. For an infinite mixture, stable F and finite P/m imply bounded loading directions, so the Gaussian expectations and Jensen bounds are justified by domination; no survival renormalisation is used. Arrival-weight uncertainty is not silently removed by plugging in the realised future target date.

## What the bound says about h1 versus h22

Only the common g and private i state coordinates enter. If H_i=(λ_i,1) on them,
v_n=λ_i²φ_g^(2n)Dgg+2λ_i(φ_gφ_i)^nDgi+φ_i^(2n)Dii≥0.
Dgi and signs can make the sequence nonmonotone; no blanket claim that every h22 gain is below every h1 gain. A valid envelope with ρ_i=max(|φ_g|,|φ_i|)<1 is
v_n≤(λ_i²+1)‖D_{g,i}‖₂ ρ_i^(2n).
At most one personal key per civil day gives n≥h; hence **G_h≤½(λ_i²+1)‖D_{g,i}‖₂ρ_i^(2h)** under that same clock law. If the common factor is near-unit, the h22 bound may remain material; if both transitions forget quickly, current-mark information decays. No actual842 φ/λ/D were read, so neither conclusion is asserted for the fitted experiment. At φ_g=φ_i=0 all future-day gains are0 despite informative current marks.

M17/task aggregation can use the original fixed evaluation weights on these conditional model gains; there is no17×h independent sample or additive shock attribution. Clock-presence and observation-quality premises must match the benchmark domain. Paid external futures data are therefore **not automatically necessary before testing whether already legally available current observations add persistent information**, but no numerical priority/capture fraction follows until the existing fitted law and legal LATE scope are actually examined under a separate approved diagnostic.

## Bounded check

`LATE_INFORMATION_PURE.py`: invented current measurement, exact pre/post covariance reduction,61-node Gaussian quadrature;12 fixed-day identities,4 random independent-clock mixtures including negative/zeroφ, same-target HELD9 semigroup and geometric-envelope checks. The fixed-day gain and mixture Jensen bounds pass to the stated numerical assertions. CHECK: `python3 -W error -m docs.plany.gibrid.research_strategy_20261217.LATE_INFORMATION_PURE` PASS. No fitting/optimizer/IO. The script prints only a synthetic PASS, not study effect sizes. Current842 quality/deep proceeds unchanged.
