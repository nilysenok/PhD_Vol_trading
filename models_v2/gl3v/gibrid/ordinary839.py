"""Frozen838 Newton/J with explicit Decimal40 accumulation; no readers."""
from decimal import Context, Decimal, ROUND_HALF_EVEN, localcontext
import numpy as np

PRECISION = 40


def decimals(value):
    value = np.asarray(value)
    return np.array([v if isinstance(v, Decimal) else Decimal.from_float(float(v))
                     for v in value.flat], dtype=object).reshape(value.shape)


def moments(x, ratio, weights, pen, beta, hessian=True):
    with localcontext(Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)) as context:
        context.prec = PRECISION
        xd, rd, wd, pd, bd = map(decimals, (x, ratio, weights, pen, beta))
        eta = xd @ bd
        try:
            t = np.array([r*(-b).exp() for r, b in zip(rd, eta)], dtype=object)
            tw = np.asarray(wd*t, float)
            if not np.isfinite(tw).all():
                return None
            penalty = sum(pd*bd*bd)/2
            raw = float(sum(wd*(t+eta))+penalty)
            delta = float(sum(wd*(t-rd+eta))+penalty)
            gd = xd.T @ (wd*(1-t))+pd*bd
            gradient = np.asarray(gd, float)
            with np.errstate(over='raise', invalid='raise', divide='raise'):
                curvature = (np.einsum('np,n,nq->pq', x, tw, x, optimize=False)
                             + np.diag(np.asarray(pen, float))) if hessian else None
        except (ArithmeticError, OverflowError):
            return None
        if not np.isfinite(raw) or not np.isfinite(gradient).all():
            return None
        if hessian and not np.isfinite(curvature).all():
            return None
        return dict(raw=raw, delta=delta, penalty=float(penalty), gradient=gradient,
                    hessian=curvature)


def solve(x, ratio, weights, pen):
    ratio, weights, pen = map(lambda value: np.asarray(value, float), (ratio, weights, pen))
    if not (np.isfinite(ratio).all() and (ratio > 0).all() and
            np.isfinite(weights).all() and (weights > 0).all() and
            np.isfinite(x).all() and np.isfinite(pen).all() and (pen > 0).all()):
        raise ValueError('ordinary fit requires finite positive responses/weights/penalty')
    beta, backtracks, overflows = np.full(x.shape[1], Decimal(0), dtype=object), 0, 0
    for iteration in range(257):
        current = moments(x, ratio, weights, pen, beta)
        if current is None:
            raise ArithmeticError('nonfinite ordinary objective at accepted iterate')
        gradient = current['gradient']
        norm = float(abs(gradient).max(initial=0.))
        if norm <= 1.e-11:
            certificate = {key: current[key] for key in ('raw', 'delta', 'penalty')}
            certificate.update(gradient_inf=norm, gradient_l2=float(np.linalg.norm(gradient)),
                iterations=iteration, backtracks=backtracks, overflow_trials=overflows,
                accumulation='Decimal40', precision=PRECISION)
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
            with localcontext(Context(prec=PRECISION, rounding=ROUND_HALF_EVEN)) as context:
                context.prec = PRECISION
                trial_beta = beta-decimals(step)*Decimal.from_float(fraction)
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
