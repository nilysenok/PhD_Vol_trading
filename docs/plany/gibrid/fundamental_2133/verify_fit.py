"""Independent 22-horizon estimation by banded Cholesky and damped Newton steps."""

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded


def weights(y, dates, arm):
    """Count each observed (name, settlement date) once before selecting horizons."""
    y = np.asarray(y, dtype=float)
    dates = np.asarray(dates, dtype="datetime64[D]")
    if arm not in range(5) or y.ndim != 3 or y.shape[1:] != (17, 22) or dates.shape != y.shape:
        raise ValueError("expected an arm from 0 to 4 and paired T by 17 by 22 arrays")
    valid = y > 0
    if np.isnat(dates[valid]).any() or not np.isfinite(y[valid]).all():
        raise ValueError("positive labels require finite values and settlement dates")
    total = sum(np.unique(dates[:, i][valid[:, i]]).size for i in range(17))
    count = valid.sum(axis=0)
    if arm == 3:
        count[:, ~np.isin(np.arange(22), [0, 4, 21])] = 0
    per_cell = np.zeros((17, 22))
    mass = total / (17 * (3 if arm == 3 else 22))
    np.divide(mass, count, out=per_cell, where=count > 0)
    return valid * per_cell


def _penalty(p, arm):
    ridge = np.ones(p)
    ridge[11:45] = 2.
    if p >= 115:
        ridge[47:115] = 2.
    if p >= 166:
        ridge[115:166] = 2.
    gamma = 0. if arm == 0 else 484.
    rho = np.ones((21, p))
    h = np.arange(1., 22.)
    if arm >= 2:
        rho[:, 7:10] = 1 - 1 / (h[:, None] + np.arange(4., 7.))
    if arm >= 3:
        rho[:, 10] = (1 + 1 / (h + 1)) * np.exp(-.2)
        if p >= 166:
            rho[:, 115:166] = rho[:, 10:11]

    def apply(beta):
        result = beta * ridge
        if gamma:
            diff = gamma * (beta[1:] - rho * beta[:-1])
            result[1:] += diff
            result[:-1] -= rho * diff
        return result

    # In horizon-major order, adjacent coefficients of the same regressor
    # are p entries apart. No cross-horizon term falls outside this band.
    band = np.zeros((p + 1, 22 * p), order="F")
    diagonal = np.broadcast_to(ridge, (22, p)).copy()
    diagonal[1:] += gamma
    diagonal[:-1] += gamma * rho**2
    band[0] = diagonal.ravel()
    band[p, :21*p] = -gamma * rho.ravel()
    return band, apply


def fit(X, R, W, arm):
    """Minimize the penalized QLIKE criterion and return a 22 by p matrix."""
    X, R, W = (np.asarray(a, dtype=float) for a in (X, R, W))
    if arm not in range(5) or X.ndim != 2 or X.shape[1] not in (45, 47, 49, 115, 117, 166, 168):
        raise ValueError("invalid arm or unsupported design width")
    if R.shape != (len(X), 22) or W.shape != R.shape:
        raise ValueError("expected 22 columns of ratios and weights")
    if (W < 0).any() or ((W > 0) & (R <= 0)).any():
        raise ValueError("nonnegative weights and positive active ratios required")
    if not all(np.isfinite(a).all() for a in (X, R, W)):
        raise ValueError("inputs must be finite")
    p = X.shape[1]
    beta = np.zeros((22, p))
    active = np.flatnonzero(W.any(axis=0))
    if active.size == 0:
        return beta
    X = np.ascontiguousarray(X)
    mass = np.ascontiguousarray(W[:, active])
    log_r = np.full_like(mass, -np.inf)
    np.log(R[:, active], out=log_r, where=mass > 0)
    base, penalty = _penalty(p, arm)
    row, col = np.tril_indices(p)
    offset = row - col
    for _ in range(80):
        log_ratio = log_r - np.dot(X, beta[active].T)
        curvature = mass * np.exp(log_ratio)
        gradient = penalty(beta)
        gradient[active] += np.dot((-mass * np.expm1(log_ratio)).T, X)
        hessian = base.copy(order="F")
        for i, h in enumerate(active):
            block = np.dot(X.T, curvature[:, i, None] * X)
            hessian[offset, h*p + col] += block[row, col]
        chol = cholesky_banded(hessian, lower=True, overwrite_ab=True, check_finite=False)
        direction = cho_solve_banded((chol, True), -gradient.ravel(), check_finite=False)
        direction = direction.reshape(22, p)
        shift = np.dot(X, direction[active].T)
        if np.max(np.abs(direction)) < 2e-13 and np.max(np.abs(shift)) < 2e-12:
            return beta + direction

        # Compare objective increments directly. expm1(-v)+v is the exact
        # likelihood remainder after removing the first-order term.
        linear = np.sum(gradient * direction)
        quadratic = .5 * np.sum(direction * penalty(direction))
        scale = min(1., 50. / max(50., -shift.min()))
        for _ in range(50):
            movement = scale * shift
            extra = np.sum(curvature * (np.expm1(-movement) + movement))
            if extra + scale * scale * quadratic <= -.9999 * scale * linear:
                beta += scale * direction
                break
            scale *= .5
        else:
            raise ArithmeticError("no descent in the banded Newton direction")
    raise ArithmeticError("22-horizon fit did not converge")


def _known_minimum(p, arm, rng):
    """Construct an exact optimum via separate 22 by 22 linear systems.

    With X=I and unit weight on observed horizons, choose each ratio so that
    the data derivative at the prescribed solution cancels its known penalty.
    This construction includes the unobserved, coupled coefficients in arm 3.
    """
    observed = np.ones(22)
    if arm == 3:
        observed[:] = 0.
        observed[[0, 4, 21]] = 1.
    weights = np.broadcast_to(observed, (p, 22)).copy()
    truth = np.empty((22, p))
    ratio = np.zeros_like(weights)
    for j in range(p):
        diff = np.zeros((21, 22))
        for h in range(1, 22):
            ratio_h = 1.
            if arm >= 2 and 7 <= j <= 9:
                a = j - 6
                ratio_h = (a+h+2) / (a+h+3)
            if arm >= 3 and (j == 10 or (p in (166, 168) and j in range(115, 166))):
                ratio_h = (h+2) / (h+1) * np.exp(-1/5)
            diff[h-1, h-1:h+1] = [-ratio_h, 1.]
        end = {45: 47, 47: 47, 49: 47, 115: 115, 117: 115, 166: 166, 168: 166}[p]
        personal = (11 <= j <= 44) or (47 <= j < end)
        matrix = np.diag(observed + (2 if personal else 1))
        if arm:
            matrix += 484 * np.dot(diff.T, diff)
        desired = rng.uniform(-.3, .3, 22)
        solution = np.linalg.solve(matrix, observed * desired)
        truth[:, j] = solution
        ratio[j] = observed * np.exp(solution) * (1 + desired - solution)
    return ratio, weights, truth


def _check_weights():
    # One fact date appears more than once for the first name, and a date
    # observed only at h2 still contributes to N with the three-horizon arm.
    y = np.zeros((3, 17, 22))
    d = np.full(y.shape, np.datetime64("NaT", "D"))
    start = np.datetime64("2015-01-05")
    for t, i, h, k in ((0, 0, 0, 3), (1, 0, 0, 4), (0, 0, 1, 4),
                       (0, 1, 4, 3), (0, 2, 1, 8), (0, 3, 21, 25)):
        y[t, i, h], d[t, i, h] = 1., start + k
    for arm in range(5):
        result = weights(y, d, arm)
        factor = 5 / (17 * (3 if arm == 3 else 22))
        expected = np.zeros_like(y)
        expected[:2, 0, 0] = factor / 2
        expected[0, 1, 4] = expected[0, 3, 21] = factor
        if arm != 3:
            expected[0, 0, 1] = expected[0, 2, 1] = factor
        np.testing.assert_array_equal(result, expected)


def _check():
    _check_weights()
    rng = np.random.default_rng(2133)
    max_coef = max_prediction = 0.
    for p in (45, 47, 49, 115, 117, 166, 168):
        probes = rng.standard_normal((83, p))
        for arm in range(5):
            r, w, truth = _known_minimum(p, arm, rng)
            result = fit(np.eye(p), r, w, arm)
            max_coef = max(max_coef, np.max(np.abs(result - truth)))
            relative = np.expm1(np.dot(probes, (result - truth).T))
            max_prediction = max(max_prediction, np.max(np.abs(relative)))
            assert np.all(fit(np.eye(p), 0*r, 0*w, arm) == 0)
    assert max(max_coef, max_prediction) < 1e-10
    print(f"PASS weights, 35 known optima, 35 empty fits, "
          f"max coefficient error {max_coef:.3g}, max relative forecast error {max_prediction:.3g}")


if __name__ == "__main__":
    _check()
