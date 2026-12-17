"""Artificial data only. Running this module cannot open any scientific artifact."""
import json
import numpy as np
from .stationary import stationary, kernel_audit, feature_split, physical_levels
from .attribution import cap_split, head_components, refit_components, policy_zero
from .losses import m17, cells, profiles, concentration, episode_registry, transfer
from .block import analyze_block
from .mixing import terminal


def fail(call):
    try:
        call()
    except (ValueError, ArithmeticError, AssertionError, np.linalg.LinAlgError):
        return
    raise AssertionError('EXPECTED_STOP')


def kernel():
    p = np.zeros((22, 22))
    for k in range(22):
        e, age = divmod(k, 11)
        p[k, e*11+min(age+1, 10)] = .7
        p[k, (1-e)*11] = .3
    operators = np.array([p, p, p])
    reward = operators*np.array([1., 2., 4.])[:, None, None]
    result = dict(p=operators, r=reward)
    for field in ('count', 'total', 'pc', 'mc', 'pa', 'ma', 'prior_probability',
                  'prior_reward', 'pooled_prior_reward'):
        result[field] = np.ones((2, 5, 2))
    return result


def run():
    k = kernel(); audit = kernel_audit(k)
    np.testing.assert_allclose(audit['level'], [1., 2., 4.], atol=1.e-14)
    fail(lambda: stationary(np.eye(3)))
    fail(lambda: stationary(np.full((3, 3), .2)))
    mu = np.array([[1., 3., 9.], [2., 5., 6.]])
    split = feature_split(mu, audit['level'])
    np.testing.assert_allclose(split['finite'], split['stationary']+split['residual'])
    wrong = np.tanh(np.log(mu[:, 1:]/mu[:, :-1])-np.log([2., 2.]))
    assert np.max(abs(wrong-split['residual'])) > .01
    scaled = feature_split(mu*7., physical_levels(audit['level'], 7.))
    np.testing.assert_allclose(scaled['stationary'], split['stationary'])
    np.testing.assert_allclose(scaled['finite'], split['finite'])
    # Finite state can change; the cut's stationary level cannot.
    np.testing.assert_array_equal(feature_split(mu*[[1, 1, 2], [1, 1, 1]], audit['level'])['stationary'], split['stationary'])
    reward = np.linspace(1., 3., 22)
    start = np.eye(22)[[0, 7]]
    finite0 = start @ reward
    finite1 = ((1.-.4)*start+.4*(start@k['p'][1])) @ reward
    assert finite0[0] != finite0[1] and np.max(abs(finite0-finite1)) > .01
    v, _ = stationary(k['p'][1])
    assert np.isfinite(v @ reward)  # Same limit for both ages and pi values.
    mixing = terminal(audit, np.array([[0, 1], [1, 8]]), np.array([0., .4]), np.ones(2), 22)
    assert mixing['terminal_TV'].shape == (2, 3)
    capped = cap_split(np.array([.6, -.6, 0.]), [.4, -.4, .8], [-1.4, 1.4, -.9])
    np.testing.assert_allclose(capped['actual'], capped['stationary']+capped['residual'])
    x = np.column_stack((np.array([.2, -.3]), split['finite']))
    head = dict(S_private=np.linspace(-.2, .2, 17), S_shared=np.array([.1, .2, -.4, .7]),
                H_private=np.linspace(-.1, .1, 17), H_shared=np.array([-.1, .3, -.2]))
    c = head_components(head, x, split, np.array([0, 16]))
    refit = refit_components(head, x, np.array([0, 16]))
    np.testing.assert_allclose(refit['actual'], refit['raw_total']+refit['cap_residual'])
    assert policy_zero((2, 17), 'C_ONLY')['fitted_HS'] is False
    y = np.arange(1., 52.).reshape(3, 17)/10
    ok, w = m17(y); control = y*np.linspace(.5, 2., 17)
    candidate = control*np.exp(np.linspace(-.3, .4, 17))
    detail = cells(y, candidate, control, w, ok)
    for groups in (np.broadcast_to(np.arange(3)[:, None], y.shape), np.arange(51).reshape(y.shape)%7):
        rows = profiles(y, candidate, control, w, ok, groups)
        report = concentration(rows)
        assert report['removed'][0]['k'] == 1 and report['removed'][1]['k'] == 5
        np.testing.assert_allclose(sum(r['profile']+r['scale'] for r in rows), detail['ordinary_delta'].sum())
    fail(lambda: m17(np.zeros((3, 17))))
    events = episode_registry([dict(branch='full', name='A', target_date='2016-01-08',
        origin='2016-01-05', h=h, gain=.1) for h in (1, 5, 22)])
    assert len(events) == 1 and events[0]['unique_event_count'] == 1
    assert events[0]['horizons'] == [1, 5, 22] and 'total_gain' not in events[0]
    transfer([dict(branch='full', h=1, contrast='SK', grouping='origin', block='2016', ordinary=1., profile=.4,
                   scale=.6, linear_gain=-1., convex_cost=0.)])
    toy_block(k)
    return dict(passed=True, actual_source_reads=0, actual_HEAD_reads=0, current_Y_reads=0,
                actual_loss_reads=0, fits=0, new_forecasts=0, source_model_admission=False)


def toy_block(k):
    n = 3; shape = (n, 17)
    s = np.arange('2016-01-05', '2016-01-08', dtype='datetime64[D]')
    lj = np.ones(shape); mu = np.broadcast_to(np.array([1., 2., 4.]), shape+(3,)).copy()
    x = np.broadcast_to(np.tanh([0., np.log(2.), np.log(2.)]), shape+(3,)).copy()
    quote = dict(tag=np.array('full'), block=np.array('2016'), h=np.array(1),
        cut=np.datetime64('2016-01-01'), names=np.array([f'N{i}' for i in range(17)]),
        s=s, query_LJ=lj, query_x=x, query_ready=np.ones(shape, bool),
        query_mu=mu, query_state=np.ones(shape+(2,), int), query_last_date=np.broadcast_to(s[:, None]-1, shape),
        process_ready=True, process_ell=np.ones(17), process_pi=np.full((17, 7), .4),
        train_s=np.empty(0, 'datetime64[D]'),
        train_v=np.empty((0, 3), 'datetime64[D]'), train_i=np.empty(0, int))
    quote.update({'process_kernel_'+key: value for key, value in k.items()})
    head = {key: quote[key] for key in ('tag', 'block', 'h', 'cut', 'names', 's', 'query_LJ', 'query_x', 'query_ready')}
    head.update(head_policy=np.array('FULL'), fit_take=np.empty(0, int),
        S_private=np.zeros(17), S_shared=np.array([0., .1, .1, .1]),
        H_private=np.zeros(17), H_shared=np.array([0., .1, .1]))
    b_h = x[..., :2] @ head['H_shared'][1:]
    b_s = x @ head['S_shared'][1:]
    head['forecasts'] = np.exp(np.array([x[..., 0]*.1, b_h, b_s, b_h]))
    fail(lambda: analyze_block(quote, head, lj, np.broadcast_to(s[:, None], shape)))
    result = analyze_block(quote, head, lj, np.broadcast_to(s[:, None]+1, shape))
    assert result['new_fits'] == 0 and result['stationary'] is not None
    assert set(result['contrasts']) == {'SH', 'SK', 'CLJ'}
    head['head_policy'] = np.array('C_ONLY')
    head['forecasts'] = np.broadcast_to(head['forecasts'][0], (4,)+shape).copy()
    for field in ('S_private', 'S_shared', 'H_private', 'H_shared'):
        del head[field]
    cold = analyze_block(quote, head, lj, np.broadcast_to(s[:, None]+1, shape))
    assert cold['components']['fitted_HS'] is False
    assert not cold['contrasts']['SH']['cells']['ordinary_delta'].any()


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
