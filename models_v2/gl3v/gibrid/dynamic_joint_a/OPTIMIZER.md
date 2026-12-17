# Synthetic optimizer wrapper for the same A objective

This wrapper is one candidate component, not a universal model for51 tasks.
It has no source adapter, actual fit schedule, numerical card or actual tau.
The frozen six core, four forward-gradient and three RTS PY files are unchanged.

`optimizer.solve(prepared,domain_start,cut,tau,options)` requires every argument.
All prepared batches must lie in the declared qualified civil domain [start,cut).
A future/outside batch is rejected before location/start/optimizer. Location c_i
is computed once from that cache's positive log observations; an unobserved name
returns UNAVAILABLE_LOCATION without fabricating c or running an optimizer.

There is one BFGS solve for the diagonal control from prior-mode theta0.
Lambda and kappa_g are held at0; all original nuisance coordinates including
full R remain free. Only if that numerical solve passes is there one full solve.
Its nuisance start equals the returned diagonal point; lambda/kappa_g follow the
single spectral construction in A_ESTIMATION. Missing civil rows are zero ONLY
in this initialization matrix. No measurement or likelihood observation is filled.
Exact stored eigenvalue ties select the larger rho, then the projection of the
first canonical basis vector with nonzero projection and positive orientation.
No closeness threshold or alternative seed is selected from outcomes.

Options must explicitly contain exactly gtol,maxiter,xrtol,c1,c2,
certificate_atol,certificate_rtol. No Boolean tolerances/caps are accepted.
The optimizer norm is infinity. There is no second solver/restart/grid/floor.
RTS/Fisher supplies the same analytic objective and gradient; final J/gradient
are recomputed by the frozen original forward-gradient implementation.
Sign gauge is canonicalized before that certificate. A numerical discrepancy
or unmet original gradient criterion remains an explicit failure.

Selection compares returned original-coordinate J, with exact ties to diagonal.
It is not a forecast comparison or threshold. If a failed full run has a finite
lower-J point, it may be reported by the same selection rule, but passed and
selected_point_usable stay false. A failed diagonal run prevents the full solve.
Maxiter, precision/line-search failure, nonfinite/factorization and certificate
failure are distinguished. Small gradient and SciPy success do not establish
local/global optimality; the embedded null can be a full-model stationary saddle.

The fake N1/N3 runs, controlled maxiter0, N17 maxiter1 and future-poison tests
are synthetic optimizer tests, not historical research trials or quality reads.
No claim is made about recovery of latent parameters or actual optimization cost.

```
python3 -W error -m models_v2.gl3v.gibrid.dynamic_joint_a.optimizer_synthetic
```
