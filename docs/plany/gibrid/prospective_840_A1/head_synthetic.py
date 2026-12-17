"""HEAD caller fixtures: invented mature labels, all-civil quotes and policies."""
import numpy as np
from models_v2.gl3v.gibrid import a1_fit_math840 as fit, a1_head_io840 as io, a1_head840 as head


def stop(call):
    try:
        call()
    except (ValueError, ArithmeticError, FloatingPointError):
        return
    raise AssertionError('EXPECTED_STOP')


def run():
    i, t = np.repeat(np.arange(9), 22), np.tile(np.arange(22), 9)
    x = np.column_stack((np.sin(t/3.), np.cos(t/5.+i), np.sin(t/2.+i/3.)))
    dates = np.arange(np.datetime64('2015-01-01'), np.datetime64('2015-01-23'))
    civil = np.arange(np.datetime64('2015-04-01'), np.datetime64('2015-04-07'))
    z = np.arange(6)[:, None]+np.arange(17)[None, :]/3.
    mu = np.exp(np.stack((.05*np.sin(z), .05*np.sin(z)+.03*np.cos(z),
                         .05*np.sin(z)+.03*np.cos(z)+.02*np.sin(z/2.)), axis=2))
    reason = np.zeros((6, 17), int); reason[0, 0] = 3; mu[0, 0] = np.nan
    at = np.array([0, 2, 4]); lj = np.ones((3, 17)); qx = np.full((3, 17, 3), np.nan)
    ready = reason[at] == 0
    qx[ready] = head.features(mu[at][ready], lj[ready])
    arrays = dict(tag=np.array('full'), block=np.array('2015Q2'), h=np.array(5),
        cut=np.datetime64('2015-04-01'), train_i=i, train_s=dates[t], train_x=x,
        train_v=dates[t, None]+np.array([1, 5, 22]).astype('timedelta64[D]'),
        train_LJ=np.ones(len(i)), train_row=t, train_key=np.full(len(i), 'full_2015Q1_5'),
        active=np.arange(9), rank=np.array([1, 1]), head_policy=np.array('FULL'),
        s=civil[at], query_LJ=lj, query_x=qx, query_ready=ready,
        civil_s=civil, civil_mu=mu, civil_reason=reason)
    ratio = np.exp(.1*x[:, 0]+.03*x[:, 1]+.02*x[:, 2])
    source_y = np.full((22, 17), np.nan); source_y[t, i] = ratio
    source_v = np.broadcast_to((dates+np.timedelta64(5, 'D'))[:, None], (22, 17)).copy()
    data = dict(h=np.array(5), tag=np.array('full'), block=np.array('2015Q1'), s=dates,
        v=source_v, L_J=np.ones((22, 17)), mask19=np.ones((22, 17), bool),
        end=np.datetime64('2015-03-31'), Y=source_y)
    calls = []
    class Fixture:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def __getitem__(self, key):
            calls.append(key)
            assert key in data, 'OUTER_OR_UNKNOWN_FIELD'
            return data[key]
    load, opaque = io.np.load, io.opaque
    io.np.load = lambda *a, **k: Fixture()
    io.opaque = lambda p: '1'*64
    records = {'full_2015Q1_5': dict(file='full_2015Q1_5.npz', sha256='1'*64)}
    try:
        choice, specs, take = fit.prepare(arrays)
        r, y, denominator = io.mature_responses(arrays, take, records)
        np.testing.assert_array_equal(r, ratio)
        result, parameters = fit.fit(choice, specs, r)
        output = fit.issue(arrays, choice, parameters, np.ones((6, 17)))
        assert all(bool(result['fitted_'+rule]) for rule in head.RULES)
        assert (output['forecasts'][:, 0, 0] == 1.).all()
        assert (output['civil_forecasts'][:, 0, 0] == 1.).all()
        data['h'] = np.array(1)
        stop(lambda: io.mature_responses(arrays, take, records))
        data['h'] = np.array(5)
        late = dict(arrays, train_v=arrays['train_v'].copy())
        late['train_v'][:, 2] = arrays['cut']
        stop(lambda: fit.prepare(late))
        wrong = dict(arrays, train_key=np.full(len(i), 'full_2016_5'))
        stop(lambda: io.mature_responses(wrong, take, records))
        collinear = x.copy(); collinear[:, 2] = collinear[:, 0]
        one = dict(arrays, train_x=collinear, rank=np.array([1, 0]), head_policy=np.array('C_ONLY'))
        policy, ss, tt = fit.prepare(one)
        rr, _, _ = io.mature_responses(one, tt, records)
        fitted, params = fit.fit(policy, ss, rr)
        assert bool(fitted['fitted_C']) and not bool(fitted['fitted_H']) and not bool(fitted['fitted_S'])
        co = fit.issue(one, policy, params, np.ones((6, 17)))
        for row in (1, 2, 3):
            np.testing.assert_array_equal(co['forecasts'][0], co['forecasts'][row])
            np.testing.assert_array_equal(co['civil_forecasts'][0], co['civil_forecasts'][row])
        keep = i < 8
        cold = dict(arrays, active=np.arange(8), rank=np.array([0, 0]), head_policy=np.array('COLD_LJ'))
        for key in ('train_i', 'train_s', 'train_x', 'train_v', 'train_LJ', 'train_row', 'train_key'):
            cold[key] = cold[key][keep]
        policy, ss, tt = fit.prepare(cold)
        assert len(tt) == 0
        fitted, params = fit.fit(policy, ss, np.empty(0))
        co = fit.issue(cold, policy, params, np.ones((6, 17)))
        np.testing.assert_array_equal(co['forecasts'], np.ones((4, 3, 17)))
        assert 'Y' in calls and 'mask19' in calls
    finally:
        io.np.load, io.opaque = load, opaque
    print('PASS: HEAD synthetic FULL/C_ONLY/COLD, Decimalcerts, activeY/horizon/purge, nativecivilprojection; actualreads0')


if __name__ == '__main__':
    run()
