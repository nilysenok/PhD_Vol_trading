"""Pure frozen R1 ordinary objective and shared/private prediction; no readers."""
import sys
import numpy as np

SHARED = {'N': 1, 'A': 4, 'V': 6}


def active_set(index, vintage, q, common):
    counts, dates, levels = np.zeros(17, int), np.zeros(17, int), np.zeros(17, int)
    for i in range(17):
        take = common & (index == i)
        counts[i] = int(take.sum())
        dates[i] = len(np.unique(vintage[take]))
        levels[i] = len(np.unique(q[take], axis=0))
    active = (counts >= 22) & (dates >= 4) & (levels >= 3)
    return active, counts, dates, levels


def design(index, origin, z, c, q, active, rule):
    """Only active rows are returned. No response argument or inactive labels."""
    ids = np.flatnonzero(active)
    if len(ids) < 9:
        raise ValueError('global cold: fewer than nine private-active names')
    take = np.flatnonzero(np.isin(index, ids))
    counts = np.bincount(index[take], minlength=17)
    if min(counts[ids]) < 22:
        raise ValueError('private active rows below frozen minimum')
    d = len(np.unique(origin[take]))
    n, shared = len(take), SHARED[rule]
    x = np.zeros((n, 3*len(ids)+shared))
    local = np.searchsorted(ids, index[take])
    if not all(np.isfinite(value[take]).all() for value in (z, c, q)):
        raise ValueError('active training input is unknown')
    for column in range(3):
        x[np.arange(n), 3*local+column] = z[take, column]
    common = np.column_stack((np.ones(n), c[take], q[take]))
    x[:, 3*len(ids):] = common[:, :shared]
    weights = d / (17.*counts[index[take]])
    pen = np.r_[np.full(3*len(ids), 22./17.), np.full(shared, 22.)]
    np.testing.assert_allclose(weights.sum(), d*len(ids)/17., rtol=1.e-14)
    return dict(x=x, weights=weights, pen=pen, take=take, ids=ids, D=d, counts=counts)


def moments(x, ratio, weights, pen, beta, hessian=True):
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            eta = np.einsum('np,p->n', x, beta, optimize=False)
            t = np.empty_like(ratio)
            direct = abs(eta) < 650.
            t[direct] = ratio[direct]*np.exp(-eta[direct])
            t[~direct] = np.exp(np.log(ratio[~direct])-eta[~direct])
            penalty = .5*np.dot(pen, beta*beta)
            raw = float(np.dot(weights, t+eta)+penalty)
            delta = float(np.dot(weights, t-ratio+eta)+penalty)
            gradient = np.einsum('np,n->p', x, weights*(1.-t), optimize=False)+pen*beta
            curvature = np.einsum('np,n,nq->pq', x, weights*t, x, optimize=False)+np.diag(pen) if hessian else None
        if not np.isfinite(raw) or not np.isfinite(gradient).all():
            return None
        if hessian and not np.isfinite(curvature).all():
            return None
        return dict(raw=raw, delta=delta, penalty=float(penalty), gradient=gradient,
                    hessian=curvature)
    except FloatingPointError:
        return None


def solve(x, ratio, weights, pen):
    ratio, weights, pen = map(lambda value: np.asarray(value, float), (ratio, weights, pen))
    if not (np.isfinite(ratio).all() and (ratio > 0).all() and
            np.isfinite(weights).all() and (weights > 0).all() and
            np.isfinite(x).all() and np.isfinite(pen).all() and (pen > 0).all()):
        raise ValueError('ordinary fit requires finite positive responses/weights/penalty')
    beta, backtracks, overflows = np.zeros(x.shape[1]), 0, 0
    for iteration in range(257):
        current = moments(x, ratio, weights, pen, beta)
        if current is None:
            raise ArithmeticError('nonfinite ordinary objective at accepted iterate')
        gradient = current['gradient']
        norm = float(abs(gradient).max(initial=0.))
        if norm <= 1.e-11:
            certificate = {key: current[key] for key in ('raw', 'delta', 'penalty')}
            certificate.update(gradient_inf=norm, gradient_l2=float(np.linalg.norm(gradient)),
                iterations=iteration, backtracks=backtracks, overflow_trials=overflows)
            return beta, certificate
        if iteration == 256:
            break
        step = np.linalg.solve(current['hessian'], gradient)
        descent = float(np.dot(gradient, step))
        if not np.isfinite(step).all() or descent <= 0:
            raise ArithmeticError('non-descent Newton direction')
        accepted = False
        for exponent in range(81):
            fraction = 2.**(-exponent)
            trial_beta = beta-fraction*step
            trial = moments(x, ratio, weights, pen, trial_beta, hessian=False)
            if trial is None:
                overflows += 1
            else:
                armijo = trial['raw'] <= current['raw']-1.e-4*fraction*descent
                rounded = abs(trial['raw']-current['raw']) <= 32*np.finfo(float).eps*max(1., abs(current['raw']))
                smaller_gradient = abs(trial['gradient']).max(initial=0.) < norm
                if armijo or (rounded and smaller_gradient):
                    beta, accepted = trial_beta, True
                    backtracks += exponent
                    break
        if not accepted:
            raise ArithmeticError(f'Newton line search stalled; gradient_inf={norm:.17g}')
    raise ArithmeticError(f'ordinary fit failed frozen gradient certificate: {norm:.17g}')


def unpack(beta, ids, rule):
    private, shared = np.zeros((17, 3)), np.zeros(6)
    private[ids] = beta[:3*len(ids)].reshape(-1, 3)
    shared[:SHARED[rule]] = beta[3*len(ids):]
    assert (private[~np.isin(np.arange(17), ids)] == 0).all()
    return private, shared


def predict(private, shared, active, parent, z, c, q, q0, source_known, pathvalid, legacy_valid):
    """Three fitted N/A/V heads; K reuses fitted V. Private NaNs never dotted."""
    common_ready = (source_known[:, None] & pathvalid & np.isfinite(parent) & (parent > 0))
    private_ready = common_ready & active[None, :] & legacy_valid & np.isfinite(z).all(2)
    global_ready = active.sum() >= 9
    eligible = common_ready & (~active[None, :] | private_ready) & global_ready
    common_only = eligible & ~active[None, :]
    out = np.broadcast_to(parent, (4, *parent.shape)).copy()
    uncapped = np.full(out.shape, np.nan)
    capped = np.full(out.shape, np.nan)
    t, i = np.where(eligible)
    tp, ip = np.where(eligible & active[None, :])
    for k, rule in enumerate(('N', 'A', 'V', 'K')):
        fitted = min(k, 2)
        query_q = q[t] if rule != 'K' else np.broadcast_to(q0, (len(t), 2))
        basis = np.column_stack((np.ones(len(t)), c[t], query_q))
        width = SHARED['V' if rule == 'K' else rule]
        if not np.isfinite(basis[:, :width]).all():
            raise ValueError('common-ready source basis is unknown')
        uncapped[k, t, i] = np.einsum('np,p->n', basis[:, :width], shared[fitted, :width], optimize=False)
        uncapped[k, tp, ip] += np.einsum('ij,ij->i', z[tp, ip], private[fitted, ip])
        capped[k, t, i] = np.clip(uncapped[k, t, i], -.5, .5)
        out[k, t, i] = parent[t, i]*np.exp(capped[k, t, i])
    return out, dict(common_ready=common_ready, private_ready=private_ready,
        private_cold=~active, common_only=common_only, eligible=eligible,
        fallback=~eligible, uncapped=uncapped, capped=capped)


def self_test():
    rng = np.random.default_rng(8381)
    counts = np.array([30]*9+[0, 6, 21, 0, 6, 21, 0, 6])
    ids = np.repeat(np.arange(17), counts)
    vintages = np.concatenate([np.arange(count)//5 for count in counts])
    coordinates = np.column_stack((np.arange(len(ids)) % 3, np.arange(len(ids)) % 5))
    active_fixture, got_counts, _, _ = active_set(ids, vintages, coordinates, np.ones(len(ids), bool))
    np.testing.assert_array_equal(got_counts, counts)
    np.testing.assert_array_equal(active_fixture, np.arange(17) < 9)
    index = np.repeat(np.arange(9), 30)
    # Disjoint personal clocks: true union D is much greater than max n_i.
    origins = np.concatenate([np.arange(30)+2*i for i in range(9)])
    z, c, q = (rng.uniform(-1., 1., (len(index), p)) for p in (3, 3, 2))
    active = np.arange(17) < 9
    d = design(index, origins, z, c, q, active, 'V')
    assert d['D'] == 46 and d['D'] > max(d['counts'])
    all_index, all_origin = np.repeat(np.arange(17), 30), np.tile(np.arange(30), 17)
    all_design = design(all_index, all_origin, np.zeros((510, 3)), np.zeros((510, 3)),
        np.zeros((510, 2)), np.ones(17, bool), 'V')
    assert all_design['x'].shape == (510, 57) and all_design['D'] == 30
    np.testing.assert_array_equal(all_design['weights'], np.full(510, 1./17.))
    ratio = rng.lognormal(0., .3, len(index))
    beta, cert = solve(d['x'], ratio, d['weights'], d['pen'])
    assert cert['gradient_inf'] <= 1.e-11
    b = rng.normal(0., .02, len(beta))
    value = moments(d['x'], ratio, d['weights'], d['pen'], b)
    eps, eye = 1.e-5, np.eye(len(beta))
    fd = np.array([(moments(d['x'], ratio, d['weights'], d['pen'], b+eps*e)['raw']-
                    moments(d['x'], ratio, d['weights'], d['pen'], b-eps*e)['raw'])/(2*eps) for e in eye])
    np.testing.assert_allclose(fd, value['gradient'], atol=1.e-8, rtol=1.e-8)
    hd = np.stack([(moments(d['x'], ratio, d['weights'], d['pen'], b+eps*e)['gradient']-
                    moments(d['x'], ratio, d['weights'], d['pen'], b-eps*e)['gradient'])/(2*eps) for e in eye], axis=1)
    np.testing.assert_allclose(hd, value['hessian'], atol=1.e-8, rtol=1.e-8)
    assert np.linalg.eigvalsh(value['hessian']).min() >= 22./17.-1.e-10
    heavy = np.full(len(index), 1.e-8); heavy[0] = 1.e12
    _, cert = solve(d['x'], heavy, d['weights'], d['pen'])
    assert cert['gradient_inf'] <= 1.e-11
    assert moments(np.ones((1, 1)), np.ones(1), np.ones(1), np.ones(1), np.array([-2000.])) is None
    _, hard = solve(np.array([[1.e-8], [-1.]]), np.array([1.e12, 1.]), np.ones(2), np.ones(1))
    assert hard['overflow_trials'] > 0 and hard['backtracks'] > 0 and hard['gradient_inf'] <= 1.e-11
    neutral, cert = solve(d['x'], np.ones(len(index)), d['weights'], d['pen'])
    np.testing.assert_array_equal(neutral, np.zeros(len(beta)))
    pp, ss = unpack(beta, d['ids'], 'V')
    private, shared = np.stack((pp, pp, pp)), np.stack((ss, ss, ss))
    query_z = rng.uniform(-1, 1, (4, 17, 3)); query_z[:, 9:] = np.nan
    query_z[0, 0] = np.nan
    source_known, valid = np.array([1, 1, 0, 1], bool), np.ones((4, 17), bool)
    pred, details = predict(private, shared, active, np.ones((4, 17)), query_z,
        rng.uniform(-1, 1, (4, 3)), rng.uniform(-1, 1, (4, 2)), np.zeros(2),
        source_known, valid, valid)
    assert details['common_only'][0, 9] and not details['eligible'][0, 0]
    np.testing.assert_array_equal(pred[:, 0, 0], np.ones(4))
    np.testing.assert_array_equal(pred[:, 2], np.ones((4, 17)))
    pred, _ = predict(private, shared, np.arange(17) < 8, np.ones((4, 17)), query_z,
        np.ones((4, 3)), np.ones((4, 2)), np.zeros(2), source_known, valid, valid)
    np.testing.assert_array_equal(pred, np.ones_like(pred))
    print('PASS: R1 union-D/fixed17/ordinary-FD/heavy-tail/overflow/common-only/global-cold')


if __name__ == '__main__':
    if '--self-test' not in sys.argv:
        raise SystemExit('pure core: use --self-test; no real readers')
    self_test()
