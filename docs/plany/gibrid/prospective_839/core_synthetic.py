"""Pure production839 audit; synthetic inputs only, no historical readers."""
import numpy as np
from models_v2.gl3v.gibrid import core839 as core


def main():
    rng = np.random.default_rng(8393)
    m, n = 17, 26
    index = np.repeat(np.arange(m), n)
    origin = np.concatenate([np.arange(n)+i for i in range(m)])
    z, c, q = (rng.uniform(-1, 1, (m*n, k)) for k in (3, 3, 2))
    c = (c+1)/2
    active = np.ones(17, bool)
    ratio = rng.lognormal(0, .3, m*n)
    permutation = rng.permutation(17)
    for rule in ('I', 'S'):
        spec = core.design(index, origin, z, c, q, active, rule)
        x, weights, pen = (spec[key] for key in ('x', 'weights', 'pen'))
        beta, cert = core.solve(x, ratio, weights, pen)
        assert cert['gradient_inf'] <= 1.e-11
        trial = rng.normal(0, .02, len(beta))
        direction = rng.normal(0, 1, len(beta)); direction /= np.linalg.norm(direction)
        eps = 1.e-5
        center = core.moments(x, ratio, weights, pen, trial)
        plus = core.moments(x, ratio, weights, pen, trial+eps*direction)
        minus = core.moments(x, ratio, weights, pen, trial-eps*direction)
        np.testing.assert_allclose((plus['raw']-minus['raw'])/(2*eps), np.einsum('p,p->', center['gradient'], direction, optimize=False), atol=1.e-8)
        np.testing.assert_allclose((plus['gradient']-minus['gradient'])/(2*eps), np.einsum('pq,q->p', center['hessian'], direction, optimize=False), atol=1.e-8)
        assert np.linalg.eigvalsh(np.asarray(center['hessian'], float)).min() >= 22/17-1.e-12
        other = core.design(permutation[index], origin, z, c, q, active, rule)
        rotated, other_cert = core.solve(other['x'], ratio, other['weights'], other['pen'])
        np.testing.assert_allclose(np.einsum('np,p->n', x, np.asarray(beta, float), optimize=False), np.einsum('np,p->n', other['x'], np.asarray(rotated, float), optimize=False), atol=1.e-11, rtol=1.e-11)
        np.testing.assert_allclose(cert['raw'], other_cert['raw'], atol=1.e-11)
        params = core.unpack(beta, spec)
        query_z = np.zeros((m*n, 17, 3)); query_z[np.arange(m*n), index] = z
        valid = np.ones((m*n, 17), bool)
        output, detail = core.predict(params, active, np.ones((m*n, 17)), query_z,
            c, q, np.zeros(2), np.ones(m*n, bool), valid, valid)
        np.testing.assert_allclose(detail['uncapped'][0, np.arange(m*n), index], np.einsum('np,p->n', x, np.asarray(beta, float), optimize=False), atol=1.e-13)
        _, equal = core.predict(params, active, np.ones((m*n, 17)), query_z,
            c, np.zeros_like(q), np.zeros(2), np.ones(m*n, bool), valid, valid)
        np.testing.assert_array_equal(equal['uncapped'][0], equal['uncapped'][1])
        cold, cold_details = core.predict(params, np.arange(17) < 8, np.ones((m*n, 17)), query_z,
            c, q, np.zeros(2), np.ones(m*n, bool), valid, valid)
        np.testing.assert_array_equal(cold, 1.)
        assert not cold_details['eligible'].any()
        heavy = np.full(m*n, 1.e-8); heavy[0] = 1.e6
        _, heavy_cert = core.solve(x, heavy, weights, pen)
        assert heavy_cert['gradient_inf'] <= 1.e-11
    assert core.moments(np.ones((1, 1)), np.ones(1), np.ones(1), np.ones(1), np.array([-2000.])) is None
    _, hard = core.solve(np.array([[1.e-8], [-1.]]), np.array([1.e12, 1.]), np.ones(2), np.ones(1))
    assert hard['overflow_trials'] > 0 and hard['backtracks'] > 0 and hard['gradient_inf'] <= 1.e-11
    # Rank fallback is literally the same fitted I predictor, not S with a false certificate.
    constant = np.full_like(q, .2)
    matched = core.design(index, origin, z, c, constant, active, 'I')
    full = core.design(index, origin, z, c, constant, active, 'S')
    assert not core.rank_gate(matched, full)['passed']
    fitted_i, certificate_i = core.solve(matched['x'], ratio, matched['weights'], matched['pen'])
    pars_i = core.unpack(fitted_i, matched)
    np.testing.assert_array_equal(pars_i['delta'], 0.)
    fallback, _ = core.predict(pars_i, active, np.ones((m*n, 17)), query_z,
        c, q, np.zeros(2), np.ones(m*n, bool), valid, valid)
    np.testing.assert_array_equal(fallback[0], fallback[1])
    assert certificate_i['gradient_inf'] <= 1.e-11
    print('PASS: synthetic121/153 FD/Hessian/permutation/forward-design/heavy-tail/q0/cold/I-only fallback')


if __name__ == '__main__':
    main()
