"""Pure frozen-kernel diagnostics; no source, fitted-output or target readers."""
import numpy as np
from .maths import dot, left_vector

TOL = 1.e-10  # Integrity tolerance, never a forecast/candidate parameter.


def stationary(p):
    p = np.asarray(p, float)
    if p.ndim != 2 or p.shape[0] != p.shape[1] or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('STOCHASTIC_MATRIX_REQUIRED')
    np.testing.assert_allclose(p.sum(1), 1., atol=TOL, rtol=0.)
    a = p.T - np.eye(len(p))
    a[-1] = 1.
    rhs = np.zeros(len(p)); rhs[-1] = 1.
    v = np.linalg.solve(a, rhs)
    residual = float(np.max(abs(left_vector(v, p) - v)))
    if residual > TOL or v.min() <= 0 or abs(v.sum()-1.) > TOL:
        raise ArithmeticError('UNIQUE_POSITIVE_STATIONARY_IDENTITY_FAILED')
    return v, dict(residual=residual, minimum=float(v.min()), total=float(v.sum()))


def kernel_audit(kernel):
    """Keep pooled raw rewards/priors distinct from native-LJ teacher metadata."""
    p, r = np.asarray(kernel['p']), np.asarray(kernel['r'])
    if p.shape != (3, 22, 22) or r.shape != p.shape:
        raise ValueError('FROZEN_A1_KERNEL_SHAPE')
    if not np.isfinite(r).all() or (r < 0).any():
        raise ValueError('FINITE_NONNEGATIVE_REWARD_OPERATOR')
    np.testing.assert_array_equal(p[1], p[2])
    vectors, checks, levels, transitions = [], [], [], []
    for rule in range(3):
        v, check = stationary(p[rule])
        vectors.append(v); checks.append(check)
        reward = r[rule].sum(1)
        levels.append(float(dot(v, reward)))
        for state in range(22):
            regime, age0 = divmod(state, 11)
            stay = regime*11 + min(age0+1, 10)
            flip = (1-regime)*11
            transitions.append(dict(rule='CHS'[rule], regime=regime, age=age0+1,
                occupation=float(v[state]), stay=float(p[rule, state, stay]),
                hazard=float(p[rule, state, flip]), reward=float(reward[state]),
                stationary_reward=float(v[state]*reward[state])))
    np.testing.assert_allclose(vectors[1], vectors[2], atol=TOL, rtol=0.)
    return dict(p=p.copy(), r=r.copy(), v=np.array(vectors), level=np.array(levels), checks=checks,
                transitions=transitions,
                source={k: np.asarray(kernel[k]).copy() for k in
                    ('count', 'total', 'pc', 'mc', 'pa', 'ma', 'prior_probability',
                     'prior_reward', 'pooled_prior_reward')})


def feature_split(mu, stationary_levels):
    """Last axis C/H/S. Residual means x-x_infinity, not tanh(log-difference)."""
    mu, z = np.asarray(mu, float), np.asarray(stationary_levels, float)
    if mu.shape[-1] != 3 or z.shape[-1] != 3 or not (np.isfinite(mu).all() and
            np.isfinite(z).all() and (mu > 0).all() and (z > 0).all()):
        raise ValueError('POSITIVE_PHYSICAL_LEVELS_REQUIRED')
    x = np.tanh(np.log(mu[..., 1:])-np.log(mu[..., :-1]))
    limit = np.broadcast_to(np.tanh(np.log(z[..., 1:])-np.log(z[..., :-1])), x.shape)
    residual = x-limit
    np.testing.assert_allclose(limit+residual, x, atol=2.e-16, rtol=0.)
    return dict(finite=x, stationary=limit.copy(), residual=residual)


def physical_levels(level, ell):
    ell = np.asarray(ell, float)
    if not np.isfinite(ell).all() or (ell <= 0).any():
        raise ValueError('POSITIVE_CUT_FIXED_ELL_REQUIRED')
    return ell[..., None]*np.asarray(level)
