"""Pure HEAD preparation, Decimal minima and all-civil/native issue formulas."""
import numpy as np
from . import a1_head840 as head
from .codec839 import encode

CERT = ('raw', 'delta', 'penalty', 'gradient_inf', 'gradient_l2',
        'iterations', 'backtracks', 'overflow_trials')


def prepare(arrays):
    index, s, x = (arrays['train_'+k] for k in ('i', 's', 'x'))
    counts = np.bincount(index, minlength=17)
    active = np.flatnonzero(counts >= 22)
    np.testing.assert_array_equal(active, arrays['active'])
    specs = {}
    if len(active) >= 9:
        specs = {r: head.design(index, s, x, r) for r in head.RULES}
        rank = head.rank_gate(*(specs[r] for r in head.RULES))
        np.testing.assert_array_equal(rank['ranks'], arrays['rank'])
    choice = head.policy(len(active), arrays['rank'])
    if choice != str(arrays['head_policy']):
        raise ValueError('A1_HEAD_POLICY_REPLAY_DIFFERS')
    take = specs['C']['take'] if specs else np.empty(0, int)
    if len(take) and not (arrays['train_v'][take, 2] < arrays['cut']).all():
        raise ValueError('A1_HEAD_IMMATURE_SELECTED_ROWS')
    return choice, specs, take


def fit(choice, specs, ratio):
    result, parameters = dict(certificate_columns=np.array(CERT)), {}
    rules = () if choice == 'COLD_LJ' else ('C',) if choice == 'C_ONLY' else head.RULES
    if choice not in ('COLD_LJ', 'C_ONLY', 'FULL'):
        raise ValueError('A1_UNKNOWN_POLICY')
    for rule in head.RULES:
        result['fitted_'+rule] = np.array(rule in rules)
        result[rule+'_beta_decimal'] = np.empty(0, dtype='U96')
        result[rule+'_beta_decimal_precision'] = np.array(40)
        result[rule+'_certificate'] = np.empty(0)
        if rule not in rules:
            continue
        spec = specs[rule]
        if len(ratio) != len(spec['take']):
            raise ValueError('A1_RATIO_ACTIVE_SUBSET_SHAPE')
        beta, certificate = head.solve(spec['x'], ratio, spec['weights'], spec['pen'])
        parameters[rule] = head.unpack(beta, spec)
        result.update({rule+'_'+k: v for k, v in encode(beta).items()})
        result[rule+'_certificate'] = np.array([certificate[k] for k in CERT])
        result[rule+'_design'], result[rule+'_weights'], result[rule+'_pen'] = spec['x'], spec['weights'], spec['pen']
        result[rule+'_private'], result[rule+'_shared'] = parameters[rule]
    result['parameter_source'] = np.array(choice)
    return result, parameters


def issue(arrays, choice, parameters, civil_lj):
    lj, x, ready = arrays['query_LJ'], arrays['query_x'], arrays['query_ready']
    n = len(lj)
    f, eta = head.predict_with_policy(choice, parameters, lj.reshape(-1), np.tile(np.arange(17), n),
                                      x.reshape(-1, 3), ready.reshape(-1))
    civil_ready = arrays['civil_reason'] == 0
    if civil_lj.shape != civil_ready.shape or civil_lj.shape[1] != 17:
        raise ValueError('A1_CIVIL_ANCHOR_SHAPE')
    civil_x = np.full(civil_lj.shape+(3,), np.nan)
    if civil_ready.any():
        civil_x[civil_ready] = head.features(arrays['civil_mu'][civil_ready], civil_lj[civil_ready])
    cf, ce = head.predict_with_policy(choice, parameters, civil_lj.reshape(-1),
        np.tile(np.arange(17), len(civil_lj)), civil_x.reshape(-1, 3), civil_ready.reshape(-1))
    at = arrays['civil_s'].searchsorted(arrays['s'])
    np.testing.assert_array_equal(arrays['civil_s'][at], arrays['s'])
    np.testing.assert_array_equal(civil_lj[at], lj)
    projection = cf.reshape(4, len(civil_lj), 17)[:, at]
    expected = f.reshape(4, n, 17)
    if np.max(abs(projection-expected), initial=0.) > 1e-11 or np.max(abs((projection-expected)/expected), initial=0.) > 1e-11:
        raise ValueError('A1_CIVIL_NATIVE_FORMULA_MISMATCH')
    return dict(forecasts=projection, eta=ce.reshape(4, len(civil_lj), 17)[:, at],
                civil_forecasts=cf.reshape(4, len(civil_lj), 17), civil_eta=ce.reshape(4, len(civil_lj), 17),
                civil_LJ=civil_lj, civil_x=civil_x)


def support(arrays, output):
    f, active = output['forecasts'], arrays['active']
    count = np.zeros((17, 3), int)
    for i in active:
        ready = arrays['query_ready'][:, i]
        sh = abs(np.log(f[2, ready, i]/f[1, ready, i])) > 1e-12
        sk = abs(np.log(f[2, ready, i]/f[3, ready, i])) > 1e-12
        count[i] = [ready.sum(), sh.sum(), sk.sum()]
    return count, bool(((count[active] >= 22).all(axis=1)).sum() >= 9)
