"""Invented arrays only. Does not read data, source manifests or outputs."""
import json
import numpy as np
from models_v2.gl3v.gibrid import a1_kernel840 as k, a1_head840 as h, a1_process840 as process


def require_stop(call):
    try:
        call()
    except (ValueError, ArithmeticError, FloatingPointError):
        return
    raise AssertionError('EXPECTED_TYPED_STOP')


def run():
    seq = np.ones(90)
    valid = np.ones(90, bool)
    e, a = k.states(seq, valid)
    assert (e[:22] == -1).all() and (a[:32] == 0).all() and a[32] == 11
    valid[40] = False
    eg, ag = k.states(seq, valid)
    assert (eg[40:63] == -1).all() and (ag[40:73] == 0).all() and ag[73] == 11
    changed = seq.copy(); changed[80:] = 99.
    ec, ac = k.states(changed, valid)
    np.testing.assert_array_equal(ec[:80], eg[:80])
    np.testing.assert_array_equal(ac[:80], ag[:80])
    require_stop(lambda: k.states([-1.], [True]))
    i = np.repeat(np.arange(9), 110)
    t = np.tile(np.arange(110), 9)
    age = 1+t % 11
    regime, en = (t//11) % 2, (t//5) % 2
    reward = 1.+(age/11.)*(1+regime)+.2*en
    w, counts, days = k.pair_measure(i, t)
    assert days == 110 and counts[9:].sum() == 0
    assert abs(w.sum()-days*9/17.) < 1e-12
    require_stop(lambda: k.pair_measure(np.r_[i, i[0]], np.r_[t, t[0]]))
    model = k.fit_kernel(regime, age, en, reward, w)
    np.testing.assert_allclose(model['p'].sum(2), 1., atol=1e-14, rtol=0.)
    assert (model['r'].sum(2) > 0).all()
    expected_r = (model['total'][0, 2, 0]+22*model['pc'][0, 0]*model['mc'][0, 0]) / (model['count'][0, 2].sum()+22)
    assert abs(model['r'][2, 2, 3]-expected_r) < 1e-14
    assert model['p'][1, 10, 11] > 0 and model['p'][1, 11, 0] > 0
    direct = k.issue(model, 0, 3, 0., 2.)
    plus = np.empty_like(direct)
    for rule in range(3):
        p, r = model['p'][rule], model['r'][rule]
        for j, horizon in enumerate((1, 5, 22)):
            path = np.eye(22)[2]
            for _ in range(horizon):
                path = np.einsum('i,ij->j', path, p, optimize=False)
            plus[rule, j] = 2.*np.sum(path*r.sum(1))
    mixed = k.issue(model, 0, 3, .3, 2.)
    np.testing.assert_allclose(mixed, .7*direct+.3*plus, atol=1e-12, rtol=0.)
    np.testing.assert_allclose(k.issue(model, 0, 3, .3, 26.), mixed*13., atol=1e-10, rtol=0.)
    constant = dict(p=model['p'], r=model['p']*7.)
    np.testing.assert_allclose(k.issue(constant, 1, 11, .3, 2.), 14., atol=1e-12, rtol=0.)
    require_stop(lambda: k.issue(model, 0, 0, .3, 2.))
    weekdays = np.tile(np.arange(7), 22)
    present = np.broadcast_to(weekdays[:, None] < 5, (154, 17)).copy()
    pi, tw = k.presence(present, weekdays)
    assert tw.min() == 22 and (pi[:, :5] > pi[:, 5:].max()).all()
    assert ((pi > 0) & (pi < 1)).all()
    require_stop(lambda: k.presence(present[:100], weekdays[:100]))
    mu, anchor = mixed[:, 1][None, :], np.array([3.])
    fx = h.features(mu, anchor)
    np.testing.assert_allclose(fx, h.features(mu*13., anchor*13.), atol=1e-14, rtol=0.)
    n = len(i)
    x = np.column_stack((np.sin(t/7.), np.cos(t/9.), np.sin(t/3.+i/5.)))
    specs = [h.design(i, t, x, rule) for rule in h.RULES]
    assert [z['x'].shape[1] for z in specs] == [10, 11, 12]
    assert h.rank_gate(*specs)['passed']
    flat = x.copy(); flat[:, 2] = 2*flat[:, 0]-flat[:, 1]
    assert not h.rank_gate(*(h.design(i, t, flat, r) for r in h.RULES))['passed']
    require_stop(lambda: h.design(i[i < 8], t[i < 8], x[i < 8], 'S'))
    ratio = np.exp(.1*x[:, 0]+.05*x[:, 2]+.01*i)
    parameters = {}
    for spec in specs:
        beta, cert = h.solve(spec['x'], ratio[spec['take']], spec['weights'], spec['pen'])
        assert cert['gradient_inf'] <= 1e-11
        private, shared = h.unpack(beta, spec)
        assert abs(private.sum()) < 1e-12 and (private[9:] == 0).all()
        parameters[spec['rule']] = private, shared
        at = np.asarray(beta, float)
        m = h.moments(spec['x'], ratio, spec['weights'], spec['pen'], at)
        assert np.linalg.eigvalsh(m['hessian']).min() >= 22/17.-1e-10
        for j in range(len(at)):
            delta = np.eye(len(at))[j]*1e-5
            g0 = h.moments(spec['x'], ratio, spec['weights'], spec['pen'], at-delta)['gradient']
            g1 = h.moments(spec['x'], ratio, spec['weights'], spec['pen'], at+delta)['gradient']
            np.testing.assert_allclose((g1-g0)/2e-5, m['hessian'][:, j], atol=1e-6, rtol=1e-6)
    query = x[:9].copy(); query[0] = np.nan
    ready = np.arange(9) > 0
    issued, eta = h.predict(parameters, np.ones(9), np.arange(9), query, ready)
    assert (issued[:, 0] == 1.).all()
    np.testing.assert_allclose(eta[2, ready]-eta[3, ready],
                               parameters['S'][1][-1]*query[ready, 2], atol=1e-14, rtol=0.)
    query[ready, 2] = 0.
    issued, _ = h.predict(parameters, np.ones(9), np.arange(9), query, ready)
    np.testing.assert_array_equal(issued[2], issued[3])
    names = [f'N{j:02}' for j in range(17)]
    ds = np.arange(np.datetime64('2014-01-01'), np.datetime64('2014-08-01'))
    dates, values = [ds.copy() for _ in names], [np.ones(len(ds)) for _ in names]
    proc = process.fit(names, dates, values, '2015-01-01')
    assert proc['ready'] and proc['active'].sum() == 17
    future = np.array(['2015-01-01', '2015-01-02'], dtype='datetime64[D]')
    extended_dates = [np.r_[d, future] for d in dates]
    extended_values = [np.r_[v, [99., 999.]] for v in values]
    issued = process.query(proc, extended_dates, extended_values, future)
    prefix = process.query(proc, dates, values, future[:1])
    np.testing.assert_array_equal(issued['mu'][:1], prefix['mu'])
    assert (issued['last_date'][:1] < future[0]).all()
    assert (issued['state'][0, :, 1] == 11).all() and (issued['state'][1, :, 1] == 1).all()
    require_stop(lambda: process.fit(names, extended_dates, extended_values, '2015-01-01'))
    print(json.dumps(dict(passed=True, source_reads=0, historical_fit=0,
                         quality=0, final=0, checks=21)))


if __name__ == '__main__':
    run()
