"""NUM §3: cache only frozen-fit enclosures, never query-dependent values."""
import mpmath as mp
from real import real, total, maximum, evaluate, rn64, rn_interval, PRECISIONS, NumericalStop


def coarse_mu_cached(B, features, fit):
    if not fit['ready']:
        return float(B), {'method': 'registered cold B'}
    q = fit['qbar']+total((x-m)*b for x, m, b in
                          zip(features[1:], fit['center'], fit['beta']))
    expr = real(B)*maximum(0, q)
    if expr.rational is not None:
        return rn64(expr)
    frozen = fit.setdefault('_interval_fit_cache', {})
    for precision in PRECISIONS:
        mp.iv.dps = precision
        if precision not in frozen:
            cache = {}
            for value in fit['beta']+fit['center']+[fit['qbar']]:
                evaluate(value, cache)
            frozen[precision] = {value: cache[value] for value in fit['beta']+fit['center']+[fit['qbar']]}
        # A query receives a copy; no current feature/fine value enters the
        # persistent prefix cache. Different precisions have separate caches.
        cache = dict(frozen[precision])
        interval = evaluate(expr, cache)
        try:
            value = rn_interval(interval)
            return value, {'method': 'frozen-fit interval RN-even', 'digits': precision,
                           'enclosure': str(interval)}
        except NumericalStop:
            pass
    raise NumericalStop('cached mu RN64 unresolved through 768 digits')
