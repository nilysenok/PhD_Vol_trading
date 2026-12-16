# Signed export 836

`early_836/bank_{branch}_{block}.npz` contains the exact warm836.bank
fields, without extra fields affecting bank_hash. bank_hash includes tag
and cut, so equal early arrays across branches need not have equal hash.

`query_{branch}_{block}.npz` is the exact warm836.query output, without Y.
origin_recorded is diagnostic and never gates a morning prediction.

`nuisance_{branch}_{block}.npz`:

- s; H / mu: (5,t,17,3), heads N,A,V,M,K; h order 1,5,22.
- stats(t,17,13): ESS N/A/V/M/K (0:5), mass N/A/V/M/K (5:10),
  temperature M (10), donor count (11), common H-known (12).
- q0 is fixed from initial83, bank_cut and bank_hash record own fit.
- Unknown H=B and mu=1 are marked storage placeholders; they are not
  forecasts used in native training. Availability is stats[...,12], not
  finiteness of the placeholder. Unknown current raw features are NaN.

`{branch}_{block}_{h}.npz`:

- original_s/v/i and train_original_mask preserve the original mature
  native history. Selected train_s/v/i intersect path and historical H-known.
- historical_H(5,n) is joined from its actual own previous nuisance
  snapshot. historical_bank_cut/hash document that join; current-bank
  reforecasting of past H is prohibited.
- train_rho = Y_h / L_J_h, train_parent_LJ and train_Y are h-specific.
- raw_train(n,10), raw_query(t,17,10):
  tN,tA,tV,tM,tK,c0,c1,c2,c3,q.
- normalizer_center/scale/range(17,10); current raw is evaluated and
  normalized only where query_Hknown. Unknown query_X is a marked numeric
  placeholder; query_X_placeholder_on_unknown=true never means readiness.
- train_X(n,14), query_X(t,17,14): intercept,KGE3,normalizedRaw10.
- active_columns(6,14) and beta(6,17,14), heads N,A,V,M,Q,K.
  Unused coefficients are exactly zero. Native gradient certificate
  applies only to active columns of the fitted head.
- fitted(6,17), source_eligible(17), source_span(17,2).
  Unfitted/cold cases have beta=0, certificates=NaN and parent fallback
  for all six heads. These are not claimed stationary optima.
- certificates(6,17,4): loss_raw, loss_delta, active grad infinity norm,
  iterations. loss_raw=loss_delta+sum(train_rho) on that name/head.
- forecasts(6,t,17), query_native_valid, query_Hknown, query_common_known.
  Shared source-dependent availability is explicit; N/A are no-value
  kernels conditional on that shared mask, not globally source-free models.

No current y or quality loss is in this support export. Bank Y and
train_Y refer only to targets mature before each own training cut.

STOP_SCHEMA0 preserves the initial full export. It incorrectly formed
numeric current raw log-ratios of unknown H placeholders before masking;
these values never entered fit or prediction. The final export forms
raw/normalization only on H-known cells, unknown raw stays NaN. The
separate equivalence audit checks every known raw, normalizer, beta,
certificate and prediction exactly against that run. It is not a new
model or an independent numerical check.
