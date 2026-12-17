"""Independent primary numerical procedure: float warmstart, original Decimal polish."""
from decimal import Decimal, localcontext
import math
import numpy as np
from .options_objective841 import CONTEXT, decimal_array, product

CERTIFICATE_LIMIT = Decimal('1e-11')


def direction(hessian, gradient, transform):
    g = np.einsum('ij,i->j', transform, gradient, optimize=False)
    h = np.einsum('ia,ij,jb->ab', transform, hessian, transform, optimize=False)
    step = np.einsum('ij,j->i', transform, np.linalg.solve(h, g), optimize=False)
    if not np.isfinite(step).all() or product(gradient, step) <= 0:
        raise ArithmeticError('841_NON_DESCENT_DIRECTION')
    return step


def warmstart(problem, transform):
    beta = np.zeros(problem.x.shape[1]); backtracks = 0
    reason = 'iteration_bound_then_original_polish'
    for iteration in range(65):
        current = problem.floating(beta)
        if current is None:
            reason = 'float_range_then_original_polish'; break
        norm = float(abs(current['gradient']).max())
        if norm <= 1.e-7:
            reason = 'warm_gradient_then_original_polish'; break
        if iteration == 64:
            break
        step = direction(current['hessian'], current['gradient'], transform)
        descent, accepted = product(current['gradient'], step), False
        for exponent in range(81):
            fraction = 2.**(-exponent)
            trial_beta = beta-fraction*step
            trial = problem.floating(trial_beta)
            if trial is None:
                continue
            armijo = trial['raw'] <= current['raw']-1.e-4*fraction*descent
            rounded = abs(trial['raw']-current['raw']) <= 32*np.finfo(float).eps*max(1., abs(current['raw']))
            if armijo or (rounded and abs(trial['gradient']).max() < norm):
                beta, accepted = trial_beta, True
                backtracks += exponent
                break
        if not accepted:
            reason = 'float_linesearch_then_original_polish'; break
    with localcontext(CONTEXT):
        original = np.array([+v for v in decimal_array(beta)], dtype=object)
    return original, dict(iterations=iteration, backtracks=backtracks, reason=reason,
                          authoritative=False)


def solve(problem, transform=None):
    p = problem.x.shape[1]
    transform = np.eye(p) if transform is None else np.asarray(transform, float)
    if transform.shape != (p, p) or not np.isfinite(transform).all():
        raise ValueError('841_PRECONDITIONER_SCHEMA')
    beta, warm = warmstart(problem, transform)
    backtracks, overflows = 0, 0
    for iteration in range(257):
        current = problem.original(beta)
        if current is None:
            raise ArithmeticError('841_NONFINITE_ACCEPTED_ORIGINAL_OBJECTIVE')
        gd = current['gradient_decimal']
        norm = max(v.copy_abs() for v in gd)
        if norm <= CERTIFICATE_LIMIT:
            certificate = {k: current[k] for k in ('raw', 'delta', 'penalty')}
            certificate.update(objective_decimal=format(current['objective_decimal'], 'E'),
                delta_decimal=format(current['delta_decimal'], 'E'), penalty_decimal=format(current['penalty_decimal'], 'E'),
                gradient_decimal=np.array([format(v, 'E') for v in gd]), gradient_inf=float(norm),
                gradient_inf_decimal=format(norm, 'E'),
                gradient_l2=math.sqrt(product(current['gradient'], current['gradient'])),
                accumulation='DIRECT_ORIGINAL_DENSE_DECIMAL40', precision=40,
                polish_iterations=iteration, polish_backtracks=backtracks, overflow_trials=overflows,
                warmstart=warm, original_certificate=True)
            return beta, certificate
        if iteration == 256:
            break
        step = direction(current['hessian'], current['gradient'], transform)
        with localcontext(CONTEXT):
            sd = decimal_array(step)
            descent = sum((g*d for g, d in zip(gd, sd)), Decimal(0))
        if descent <= 0:
            raise ArithmeticError('841_ORIGINAL_NON_DESCENT_DIRECTION')
        accepted = False
        for exponent in range(81):
            with localcontext(CONTEXT):
                fraction = Decimal(1)/(Decimal(2)**exponent)
                candidate = beta-fraction*sd
            trial = problem.original(candidate, hessian=False)
            if trial is None:
                overflows += 1; continue
            with localcontext(CONTEXT):
                armijo = trial['objective_decimal'] <= current['objective_decimal']-Decimal('.0001')*fraction*descent
            smaller = max(v.copy_abs() for v in trial['gradient_decimal']) < norm
            if armijo or (trial['objective_decimal'] <= current['objective_decimal'] and smaller):
                beta, accepted = candidate, True
                backtracks += exponent
                break
        if not accepted:
            raise ArithmeticError('841_ORIGINAL_LINESEARCH_STOP:'+str(norm))
    raise ArithmeticError('841_ORIGINAL_GRADIENT_CERTIFICATE_FAILED:'+str(norm))
