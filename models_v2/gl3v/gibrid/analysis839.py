"""Pure descriptive algebra on fixed839 issued forecasts; no readers or candidates."""
import numpy as np
from . import core839 as core, codec839 as codec
from .diagnostic833 import profile


def parameters(a, rule):
    source = str(a['parameter_source'][0 if rule == 'I' else 1])
    if source == 'COLD':
        return None
    payload = {key: a[source+'_'+key] for key in ('beta_decimal', 'beta_decimal_precision')}
    spec = dict(ids=a['ids_'+source], helmert=a['helmert'], mu=a['mu'], nu=a['nu'],
                offsets=a['offsets_'+source], rule=source)
    return core.unpack(codec.decode(payload), spec)


def components(a, rule):
    shape = a['query_LJ'].shape
    fields = {name: np.zeros(shape) for name in ('shared', 'kge', 'intercept', 'calendar', 'source')}
    params = parameters(a, rule)
    if params is None:
        return fields
    t, i = np.where(a['eligible'])
    common = np.column_stack((np.ones(len(t)), a['query_c'][t], a['query_q'][t]))
    fields['shared'][t, i] = np.einsum('np,p->n', common, params['shared'], optimize=False)
    t, i = np.where(a['eligible'] & a['active'][None, :])
    q = a['query_q'][t] if rule != 'K' else np.broadcast_to(a['q0'], (len(t), 2))
    fields['kge'][t, i] = np.einsum('np,np->n', a['query_z'][t, i], params['beta'][i], optimize=False)
    fields['intercept'][t, i] = params['intercept'][i]
    fields['calendar'][t, i] = np.einsum('np,np->n', a['query_c'][t]-params['nu'][i], params['calendar'][i], optimize=False)
    fields['source'][t, i] = np.einsum('np,np->n', (q-params['mu'][i])/2, params['delta'][i], optimize=False)
    k = {'I': 1, 'S': 2, 'K': 3}[rule]
    np.testing.assert_allclose(sum(fields.values())[a['eligible']], a['uncapped'][k][a['eligible']], atol=1.e-11, rtol=0.)
    return fields


def cost(y, candidate, control, weights, ok):
    b = np.log(candidate[ok]/control[ok])
    rho = y[ok]/control[ok]
    gain = float(np.sum(weights[ok]*(rho-1)*b))
    convex = float(np.sum(weights[ok]*rho*(np.expm1(-b)+b)))
    return dict(linear_gain=gain, convex_cost=convex, ordinary_delta=convex-gain)


def grouped_profiles(y, candidate, control, weights, ok, groups):
    result = []
    b = np.log(candidate/control)
    for key in np.unique(groups[ok]):
        mask = ok & (groups == key)
        result.append(dict(group=str(key), **profile(weights[mask], y[mask]/control[mask],
            y[mask]/candidate[mask], b[mask])))
    return result


def identities(a):
    eligible = a['eligible']
    difference = a['uncapped'][2]-a['uncapped'][3]
    error = abs(difference[eligible]-a['structural_delta_contrast'][eligible])
    assert error.max(initial=0.) <= 1.e-11
    actual = np.log(a['forecasts'][2]/a['forecasts'][3])
    clipped = a['capped'][2]-a['capped'][3]
    np.testing.assert_allclose(actual[eligible], clipped[eligible], atol=1.e-11, rtol=0.)
    params = parameters(a, 'S')
    norms = np.zeros(17) if params is None else np.linalg.norm(params['delta'], axis=1)
    if params is not None:
        np.testing.assert_allclose(params['delta'].sum(0), 0, atol=1.e-11)
    rows = []
    for j in range(len(eligible)):
        ready = eligible[j] & a['active']
        full = bool(ready[a['active']].all() and a['active'].sum() >= 9)
        raw_sum = float(difference[j, ready].sum())
        if full:
            assert abs(raw_sum) <= 1.e-11
        rows.append(dict(date=str(a['query_s'][j]), ready_active=int(ready.sum()), full_active=int(full),
            raw_logratio_sum=raw_sum, capped_logratio_sum=float(actual[j, ready].sum()),
            any_pair_cap=int((abs(a['uncapped'][2:4, j, ready]) > .5).any()),
            max_raw_identity_error=float(error.max(initial=0.))))
    return rows, norms


def self_test():
    y = np.ones((1, 2)); control = np.ones((1, 2)); candidate = np.exp(np.array([[.3, -.3]]))
    ok, weights = np.ones((1, 2), bool), np.full((1, 2), .5)
    value = grouped_profiles(y, candidate, control, weights, ok, np.array([['s', 's']]))[0]
    assert value['scale'] > 0 and abs(np.log(candidate/control).sum()) < 1.e-14
    whole = cost(y, candidate, control, weights, ok)
    np.testing.assert_allclose(value['ordinary'], whole['ordinary_delta'], atol=1.e-14)
    assert whole['convex_cost'] > 0 and whole['linear_gain'] == 0
    b, k = np.array([1., -.4]), np.array([.3, -.8])
    assert not np.array_equal(np.clip(b, -.5, .5)-np.clip(k, -.5, .5), np.clip(b-k, -.5, .5))
    from docs.plany.gibrid.prospective_839.fit_synthetic import fixture
    from .fitcore839 import fit_issue
    for m, confounded in ((8, False), (9, False), (17, True)):
        a, ratio, archived = fixture(m, confounded)
        a.update(fit_issue(a, ratio, archived), query_s=np.arange(30))
        for rule in ('I', 'S', 'K'):
            components(a, rule)
        identities(a)
    print('PASS: fixed839 components/privateidentity/cap/sumzero-nonzero-scale; synthetic only')
