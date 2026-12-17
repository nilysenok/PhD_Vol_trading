# RTS/Fisher computational equivalent: synthetic only

The frozen fixed-parameter six PY and forward-gradient four PY are unchanged.
The objective, coordinates, penalty and family are identical. There is no new
fit, hyperparameter, approximation, latent-tail truncation or observation mask.

The forward pass stores predicted/filtered mean and covariance for each batch.
A training-only RTS pass conditions these latent sufficient statistics on the
same completed PAST fit prefix. For adjacent stored times, gain
B_t=P_filtered,t F_(t+1)' P_predicted,t+1^(-1), and lag covariance
Cov(x_(t+1),x_t | past_fit)=P_smoothed,t+1 B_t'.
The returned forecast state is explicitly the last FILTER posterior. Earlier
issued states are not rewritten; no source/issued-state adapter is implemented.

For an observed masked batch let e=logRV−alpha+diag(R)/2−H m, W=R_subset^(-1),
Eee=e e'+H P_smoothed H'. Fisher's identity gives structural NLL scores:
G_alpha=−W e;
G_H=−W(e m'−H P_smoothed);
G_R=(W−W Eee W)/2 + diag(W e)/2.
The last term comes from measurement mean offset −Rii/2 and is essential.
All rows/columns are scattered into the original name domain, without filling
an absent measurement. A fixed-theta inverse is cached by observed-name subset.

For civil gap delta, F=diag(f), f=phi^delta, Q=diag(v),
v=C(1−f²), C=stationary variance. With posterior expected residual square Eres2
and E(res*x_previous), g_v=(1/v−Eres2/v²)/2, g_f=−E(res*x_previous)/v.
Accumulate g_C=g_v(1−f²), g_phi=(g_f−2C f g_v)delta phi^(delta−1).
Initial stationary score adds (1/C−E[x_initial²]/C²)/2. These structural
scores are chained through the SAME canonical parameter derivatives once,
instead of propagating222 sensitivities at every date. The exact all-missing
likelihood has zero parameter score; the forward posterior still propagates.

The only timing run used invented observations and fixed toy theta/tau.
100days: forward0.660144s, Fisher0.015874s;1000days:6.657477s vs0.163976s.
This single local comparison (~40×) is not a forecast gain or fit-time promise.
Primary tests compare all gradients, J and final FILTER state; independent
stacked-Gaussian/complex-step review remains separate. Neither small gradient
nor an embedded null point certifies an optimum. No optimizer is present.

```
python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_a.rts_synthetic --profile
```
