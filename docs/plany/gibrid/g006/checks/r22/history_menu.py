"""Deferred S expressions; same policies and strict interval issue contract."""
from fractions import Fraction as F
from functools import lru_cache
import intervals
import policies
from exact import rational
from intervals import interval, endpoints, issue


_CACHE_CONTROL = None

def enable_pure_projection_cache():
    global _CACHE_CONTROL
    if _CACHE_CONTROL is not None:
        return _CACHE_CONTROL
    original_canonical, original_projector = intervals.canonical, intervals.projector
    @lru_cache(maxsize=32)
    def canon(b, x, mu, w):
        return original_canonical(list(b), list(x), list(mu), list(w))
    def wrapped_canonical(b, x, mu, w):
        return canon(tuple(b), tuple(x), tuple(mu), tuple(w))
    intervals.canonical = wrapped_canonical
    @lru_cache(maxsize=32)
    def proj(b, x, mu, w, precision):
        return original_projector(list(b), list(x), list(mu), list(w))
    def wrapped_projector(b, x, mu, w):
        return proj(tuple(b), tuple(x), tuple(mu), tuple(w), intervals.iv.dps)
    intervals.projector = wrapped_projector
    _CACHE_CONTROL = (canon, proj)
    return _CACHE_CONTROL


def menu(b, x, mu, errors, expressions, loadings, ready):
    result, cert = policies.issue_menu(b, x, mu, errors, None, None, None, dict(D=ready['D'], U=ready['U'], S=False))
    if not ready['S']:
        return result, cert
    a = [1 / rational(u) - 1 / rational(v) for u, v in zip(b, x)]
    def builder(policy):
        def make(ctx):
            centers, betas = loadings.evaluate(ctx)
            common = sum(betas['S'], ctx.mpf(0)) / 17
            magnitudes = [abs(interval(ai) * beta) for i, ai in enumerate(a)
                          for beta in [betas['S'][i], betas['M'][i], betas['F'][i], common]]
            lo, hi = max(endpoints(v)[0] for v in magnitudes), max(endpoints(v)[1] for v in magnitudes)
            maximum = interval(lo) + ctx.mpf([0, 1]) * (interval(hi) - interval(lo))
            scale = 1 + 2 * maximum
            channel = 'S' if policy in ['S', 'SG'] else 'M' if policy == 'SM' else 'F'
            coefficients = [common] * 17 if policy == 'SG' else betas[channel]
            return [ctx.mpf('.5') + interval(ai) * beta * (expr.evaluate(ctx)[channel] - center) / (2 * scale)
                    for ai, beta, expr, center in zip(a, coefficients, expressions, centers[channel])]
        return make
    for name in ['S', 'SM', 'SF', 'SG']:
        value = issue(b, x, mu, builder(name))
        result[name], cert[name] = value['pi'], value
        if name == 'S':
            result['SN'] = value['pi_N']
    return {name: result[name] for name in policies.MENU}, cert
