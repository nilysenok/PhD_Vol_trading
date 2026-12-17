# Round 841 input implementation schema

Code preparation only. Actual readers require the separate INPUT_READ_AUTH and root release. Frozen mathematics remains K844/88f517093. No head response, current target, forecast loss or fitted head coefficient is an input to this stage.

Each of the exact 54 `early_841_inputs/{tag}_{block}_{h}.npz` packets contains:

- Identity: `tag`, `block`, `h`, `names`, `cut`, `end`, `source_native_sha`, `source_parent_sha`, `source_private_active_sha`, `source_api_grant_sha`, `source_lineage_sha`, `parameter_sha`.
- Original native mature cohort: `train_s(M)`, `train_v(M,3)`, `train_i(M)`, `train_z(M,3)`, `train_pathvalid(M)`, `train_LJ(M)`. The KGE normalization is fitted on ALL M original mature rows before source/path selection. `train_key(M)` and `train_row(M)` identify the immutable warm-quarter native source, original origin row and true horizon-specific denominator. No Y or ratio is decoded/exported here.
- Native query: `s(N)`, `query_z(N,17,3)`, `query_LJ(N,17)`, `query_legacy_valid(N,17)`, `query_pathvalid(N,17)`, `query_civil_index(N)`. Civil analogues use `civil_*` and cover every civil date cut through end.
- Source rows: `train_source_*`, `query_source_*`, `civil_source_*`, with known/date/coordinates(ell,r)/c4/exact rational ratio/status/coverage/selected dates/reasons/raw token SHA/snapshot version JSON. They are source metadata/features, not responses. Unknown transforms are NaN; query readiness explicitly excludes them.
- Fit selection: `active(m)` sorted original stock indices; `counts(17)`, `updates(17)`, `shapes(17)`, `take(n)` original cohort positions, `selected(M)`. `XA(n,3m+5)`, `Xq(n,15)`, `source_u(n)` and `geometry_*` reconstruct the nested HEAD specification. Cold packets have no fit design. The selected response later comes ONLY from train_key/train_row under the HEAD grant.
- Geometry: `geometry_D`, `geometry_weights(n)` float64 projection, exact origin weight numerator/denominator strings, centering means, c_mean, knots, basis_mean, G(5,5), JB(3,3), M(15,15). Exact HEAD observation weights reconstruct as D/(17*counts[train_i[take]]); do not substitute the float projection for the declared exact ordinary objective.
- Rank/precontrol: `policy` COLD_LJ/A_ONLY/FULL, rank(2), anchored reference/tau and spectra when defined; native and civil joint/common readiness; target-free native potential counts and potential flag. Global six gates are in manifest. No HEAD fit before all 54 packets and all six gates pass.

HEAD parameter order: private 3m, intercept 1, centered calendar 4, level 15 (P3 then C4 outer P3 row-major), final centered term-shape 1. `options_head841.prepare` consumes the nested specification returned by `options_problem841.prepare`; on disk geometry fields are prefixed `geometry_` and are reconstructed without changing values. K reuses the fitted S coefficients with only the query shape coordinate set to zero.

Stored G and JB are computed upper triangle by scalar fsum then copied to the opposite triangle. Stored M=I+kron(G,JB) is exactly symmetric in binary64. The original decoded dense matrix is authoritative; Cholesky is a numerical preconditioner only. Exact rational weighted-left CDF comparisons define knot-boundary equality. Small new contractions avoid BLAS matmul warning suppression.

The manifest binds every packet and source/version lineage. RUN_INTENT is exclusive before the first source/API/native reader. --check is a read-only deterministic replay of the same permitted input computation, not a bypass of authorization and not a HEAD/quality check.
