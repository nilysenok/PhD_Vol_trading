"""K839 ordinary log-QLIKE ridge, unconstrained fit and explicit post-fit cap."""
import sys
import numpy as np


def linear(x, beta):
    return np.einsum('np,p->n', x, beta, optimize=False)


def loss(x, r, beta):
    z = linear(x, beta)
    if np.max(np.log(r) - z, initial=-np.inf) > 650.:
        return np.inf
    return float(np.sum(r * np.expm1(-z) + z) + 11. * np.dot(beta, beta))


def terms(x, r, beta):
    z = linear(x, beta)
    w = r * np.exp(-z)
    gradient = np.einsum('np,n->p', x, 1. - w, optimize=False) + 22. * beta
    hessian = np.einsum('np,n,nq->pq', x, w, x, optimize=False) + 22. * np.eye(x.shape[1])
    return loss(x, r, beta), gradient, hessian


def fit(x, r):
    if not (np.isfinite(x).all() and np.isfinite(r).all() and (r > 0).all()):
        raise ValueError('nonfinite ordinary problem')
    beta = np.zeros(x.shape[1])
    for iteration in range(100):
        value, gradient, hessian = terms(x, r, beta)
        norm = float(abs(gradient).max(initial=0.))
        if norm <= 1.e-11:
            return beta, dict(loss_delta=value, loss_raw=value + float(r.sum()),
                              gradnorm=norm, iterations=iteration)
        step = np.linalg.solve(hessian, gradient)
        decrease = float(np.dot(gradient, step))
        assert decrease > 0. and np.isfinite(decrease)
        amount = 1.
        for _ in range(100):
            proposal = beta - amount * step
            candidate = loss(x, r, proposal)
            if candidate <= value - 1.e-4 * amount * decrease + 1.e-14 * max(1., abs(value)):
                beta = proposal
                break
            amount /= 2.
        else:
            raise ValueError('ordinary line search failed')
    raise ValueError('ordinary gradient certificate failed')


def self_test():
    rng = np.random.default_rng(836)
    x = np.column_stack([np.ones(100), rng.uniform(-1, 1, (100, 10))])
    r = np.exp(.1 * x[:, 1] + .05 * x[:, 2])
    beta, certificate = fit(x, r)
    _, g, H = terms(x, r, beta)
    assert certificate['gradnorm'] <= 1.e-11 and certificate['loss_delta'] <= 0.
    assert np.linalg.eigvalsh(H).min() >= 22. - 1.e-10
    eps = 1.e-5
    for j in range(len(beta)):
        direction = np.eye(len(beta))[j] * eps
        fd = (loss(x, r, beta + direction) - loss(x, r, beta - direction)) / (2 * eps)
        np.testing.assert_allclose(fd, g[j], atol=1.e-8)
    zero, _ = fit(x, np.ones(100))
    np.testing.assert_array_equal(zero, np.zeros(11))
    rank_def = np.tile(x[:, :1], (1, 11))
    fit(rank_def, r)
    print('PASS: ordinary ridge, neutral response, Hessian, finite differences, rank-deficient design')


if __name__ == '__main__' and '--self-test' in sys.argv:
    self_test()
