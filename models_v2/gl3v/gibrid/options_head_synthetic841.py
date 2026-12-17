"""Primary841 invented fixtures only; no file/forecast/source/native label readers."""
from decimal import Decimal, localcontext
from fractions import Fraction
import json
import math
import numpy as np
from . import options_head841 as head, options_fit841 as fit, options_predict841 as predict
from .options_objective841 import Problem, CONTEXT, decimal_array


def fail(call):
    try: call()
    except (ValueError, ArithmeticError, np.linalg.LinAlgError): return
    raise AssertionError('EXPECTED_STOP')


def fixture(m=9, roughness_scale=1.):
    rng = np.random.default_rng(841+m)
    days, n = 24, 24*m
    index = np.tile(np.arange(m), days)
    z = rng.normal(size=(n, 3))
    a = np.zeros((n, 3*m+5))
    for row, i in enumerate(index): a[row, 3*i:3*i+3] = z[row]
    a[:, 3*m] = 1.
    a[:, 3*m+1:] = rng.normal(size=(n, 4))
    v = np.array([.1, -.2, .15, .12, -.08])
    g = np.eye(5)+np.einsum('i,j->ij', v, v, optimize=False)
    jb = roughness_scale*np.array([[0., 0., 0.], [0., .3, .05], [0., .05, .6]])
    matrix = np.eye(15)+np.kron(g, jb)
    level, u = rng.normal(size=(n, 15)), rng.normal(size=n)
    lj = rng.uniform(.2, 2., n)
    y = lj*np.exp(.12*z[:, 0]+.08*level[:, 2]+.06*u+.04*rng.normal(size=n))
    w = Fraction(days, 17*days)
    geometry = dict(M=matrix, G=g, JB=jb, weights=np.full(n, float(w)),
        weight_num=np.array([str(w.numerator)]*n), weight_den=np.array([str(w.denominator)]*n), knots_valid=True)
    return dict(active=np.arange(m), XA=a, Xq=level, source_u=u, geometry=geometry,
                rank=np.array([15, 1]), policy='FULL'), dict(Y=y, LJ=lj)


def objective_checks(spec, response):
    d = head.prepare(spec, 'S'); g = spec['geometry']
    with localcontext(CONTEXT): ratio = decimal_array(response['Y'])/decimal_array(response['LJ'])
    p = Problem(d['x'], ratio, d['weights'], d['penalty'], original_penalty=d['original_penalty'],
        weight_num=g['weight_num'], weight_den=g['weight_den'])
    with localcontext(CONTEXT):
        assert p.wd[0] == Decimal(1)/17 and p.pd[0, 0] == Decimal(22)/17
        q = 3*len(spec['active'])+5
        assert p.pd[q+1, q+2] == Decimal(22)*Decimal.from_float(float(g['M'][1, 2]))
        beta = np.full(d['x'].shape[1], Decimal('.001'), dtype=object)
        at = p.original(beta, hessian=False)
        epsilon, coordinate = Decimal('1e-10'), q+1
        plus, minus = beta.copy(), beta.copy(); plus[coordinate] += epsilon; minus[coordinate] -= epsilon
        derivative = (p.original(plus, False)['objective_decimal']-p.original(minus, False)['objective_decimal'])/(2*epsilon)
        assert (derivative-at['gradient_decimal'][coordinate]).copy_abs() < Decimal('1e-17')
    return p


def issue_checks(fitted):
    rng = np.random.default_rng(11); n=5
    parent, z = np.ones((n, 17)), rng.normal(size=(n, 17, 3))
    c, level, u = rng.normal(size=(n, 4)), rng.normal(size=(n, 15)), rng.normal(size=n)
    common = np.ones((n, 17), bool); joint = common.copy(); joint[0, 0] = False
    z[:, 9:] = np.nan
    common[1] = False; c[1] = np.nan; level[1] = np.nan; u[1] = np.nan
    output = predict.predict(fitted, parent, z, c, level, u, common, joint)
    assert (output['forecasts'][:, 0, 0] == 1.).all() and (output['forecasts'][:, 1] == 1.).all()
    assert np.isfinite(output['forecasts'][:, :, 9:]).all()
    gamma = fitted['parameters']['S']['shared'][20]
    for t, i in zip(*np.where(output['ready'])):
        np.testing.assert_allclose(output['eta'][2, t, i]-output['eta'][3, t, i], gamma*u[t], atol=1e-12, rtol=0.)
    only = dict(fitted, policy='A_ONLY', parameters={'A':fitted['parameters']['A']})
    fallback = predict.predict(only, parent, z, c, np.full_like(level, np.nan), np.full_like(u, np.nan), common, joint)
    for r in range(1, 4):
        np.testing.assert_array_equal(fallback['forecasts'][0], fallback['forecasts'][r])
    # One cap, not clip of the raw S/K difference.
    fake = dict(policy='FULL', active=np.arange(9), parameters={})
    for r, width in [('A',5), ('L',20), ('S',21)]:
        shared = np.zeros(width); shared[0] = .4
        if r == 'S': shared[-1] = 2.
        fake['parameters'][r] = dict(private=np.zeros((17, 3)), shared=shared)
    issued = predict.predict(fake, np.ones((1, 17)), np.zeros((1, 17, 3)), np.zeros((1, 4)),
        np.zeros((1, 15)), np.ones(1), np.ones((1, 17), bool), np.ones((1, 17), bool))
    np.testing.assert_allclose(np.log(issued['forecasts'][2]/issued['forecasts'][3]), .1, atol=1e-14, rtol=0.)


def run():
    spec, response = fixture(); problem = objective_checks(spec, response)
    fail(lambda: fit.fit(spec, lambda: (_ for _ in ()).throw(AssertionError('NO_Y_READ'))))
    result = fit.fit(spec, response, global_precontrol_passed=True)
    minima = []
    for rule in head.RULES:
        value = result['parameters'][rule]; certificate=value['certificate']
        assert certificate['original_certificate'] and Decimal(certificate['gradient_inf_decimal']) <= Decimal('1e-11')
        assert certificate['precision'] == 40
        minima.append(Decimal(certificate['objective_decimal']))
    assert minima[2] <= minima[1] <= minima[0]
    issue_checks(result)
    cold = fit.fit(dict(active=np.array([], int), policy='COLD_LJ'),
        lambda: (_ for _ in ()).throw(AssertionError('NO_COLD_Y')), global_precontrol_passed=True)
    assert not any(cold['fitted'].values())
    only = dict(spec, policy='A_ONLY', rank=np.array([14, 1]))
    fallback = fit.fit(only, response, global_precontrol_passed=True)
    assert fallback['fitted'] == dict(A=True, L=False, S=False)
    m17, r17 = fixture(17, 1.e6)
    maximum = head.fit_rule(m17, r17, 'S')
    assert len(maximum['beta_decimal']) == 72
    assert Decimal(maximum['certificate']['gradient_inf_decimal']) <= Decimal('1e-11')
    return dict(passed=True, model='PRIMARY841_PURE_ONLY', maximum_dimension=72,
        gradient_inf=[result['parameters'][r]['certificate']['gradient_inf'] for r in head.RULES],
        gradient_max72=maximum['certificate']['gradient_inf'], actual_source_reads=0,
        actual_targets_read=0, actual_historical_fits=0)


if __name__ == '__main__': print(json.dumps(run(), sort_keys=True))
