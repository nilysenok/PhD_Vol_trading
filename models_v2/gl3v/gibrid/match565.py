"""K568. Matched turnover on the last completed personal date u, before lagging."""
import numpy as np
import pandas as pd

from .krug513_515 import BREAK

_COMMON = ['match_m', 'match_n', 'match_rank', 'match_raw', 'match_flat', 'match_sign']
W = {
    5: _COMMON.copy(),
    22: _COMMON + ['match_mean', 'pair_raw', 'pair_negative_energy', 'pair_count'],
    63: _COMMON + ['match_mean', 'triple_raw', 'triple_rank', 'triple_count'],
}
X = {5: 'match_deficit', 22: 'match_down', 63: 'match_recovery'}
OK = {k: f'match{k}_ready' for k in W}
T = {k: f'match{k}_shifted' for k in W}
COLUMNS = list(dict.fromkeys(c for k in W for c in W[k]+[X[k], T[k], OK[k]]))
_STEP = pd.Timedelta(minutes=10).value
_START = pd.Timedelta(hours=10).value
_POS = np.arange(22, dtype=np.int16)


def _grid(dates, bars, name):
    stamp = pd.DatetimeIndex(bars.timestamp)
    if stamp.hasnans or not stamp.is_unique:
        raise ValueError('invalid timestamps')
    day = stamp.normalize()
    delta = (stamp-day).as_unit('ns').asi8 - _START
    keep = (delta >= 0) & (delta <= 50*_STEP)
    if np.any(delta[keep] % _STEP):
        raise ValueError('off-grid timestamp')
    prices = bars.loc[keep, ['open','high','low','close','volume']].to_numpy(float)
    op, hi, lo, close, volume = prices.T
    if (not np.isfinite(prices).all() or (prices[:,:4] <= 0).any() or (volume < 0).any()
            or (lo > np.minimum(op, close)).any() or (hi < np.maximum(op, close)).any()):
        raise ValueError('invalid OHLCV')
    d = dates.get_indexer(day[keep])
    slot = delta[keep] // _STEP
    # Retain all personal dates even when the entire day is missing.
    body = np.zeros((len(dates), 51))
    turnover = np.zeros_like(body)
    use = (volume > 0) & (d >= 0)
    key = d[use], slot[use]
    with np.errstate(over='raise', divide='raise', invalid='raise', under='raise'):
        body[key] = np.log(close[use]/op[use])
        turnover[key] = close[use]*volume[use]
    if name == 'IRAO':
        turnover[dates == BREAK] = 0.
    return body, turnover


def _match(e, u, past_e, past_u):
    """Eligible rows only. History is 22 chronological positions, holes included."""
    valid = past_u > 0.
    n = valid.sum(1)
    # Twice H is integral. Using both ends of a tie run avoids arbitrary tie order.
    h = ((past_e < e[:,None]) & valid).sum(1) + ((past_e <= e[:,None]) & valid).sum(1)
    order = np.argsort(np.where(valid, past_e, np.inf), axis=1)
    sorted_e = np.take_along_axis(np.where(valid, past_e, np.inf), order, axis=1)
    new = sorted_e[:,1:] != sorted_e[:,:-1]
    lo = np.maximum.accumulate(np.where(np.pad(new, ((0,0),(1,0)),constant_values=True),
                                        _POS, 0), axis=1)
    hi = np.minimum.accumulate(np.where(np.pad(new, ((0,0),(0,1)),constant_values=True),
                                        _POS+1, 22)[:,::-1], axis=1)[:,::-1]
    dist = np.abs(lo+hi-h[:,None])
    dist[_POS >= n[:,None]] = 100
    # ceil(sqrt(n)) is 4 or 5 throughout the eligible range 11..22.
    border = np.partition(dist, [3,4], axis=1)[np.arange(len(n)), 3+(n>16)]
    chosen = np.empty_like(valid)
    np.put_along_axis(chosen, order, dist <= border[:,None], axis=1)
    # Next valid historical position in time, not next by rank or within chosen.
    nxt = np.minimum.accumulate(np.where(valid, _POS, 22)[:,::-1], axis=1)[:,::-1]
    shifted = np.roll(nxt, -1, axis=1)
    shifted = np.where(shifted == 22, nxt[:,:1], shifted)
    score = np.sign(past_u-u[:,None])
    alt = np.take_along_axis(score, shifted, axis=1)
    count = chosen.sum(1)
    return (n/22., h/(2*n), (score*valid).sum(1)/n, (score*chosen).sum(1)/count,
            (alt*chosen).sum(1)/count)


def _ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def _daily(body, n, a, w, x, alt):
    good = n > 0.
    m = good.sum(1)
    enough = m >= 24
    sign = np.where(good, np.sign(body), 0.)
    mean = _ratio(x.sum(1), m)
    def avg(v):
        return _ratio(v.sum(1), m)
    common = [m/51., avg(n), avg(a), avg(w), avg(good & (body == 0)), avg(sign)]
    result = dict(zip(_COMMON, common))
    result['match_mean'] = mean
    result[X[5]], result[T[5]], result[OK[5]] = mean, avg(alt), enough

    # Expand all down-minus-up pairs by their multiplicities within each class.
    weights = np.zeros_like(body)
    pairs = np.zeros(len(body), dtype=int)
    for group in (a > .5, a <= .5):
        down, up = group & (sign < 0), group & (sign > 0)
        nd, nu = down.sum(1), up.sum(1)
        weights += down*nu[:,None]-up*nd[:,None]
        pairs += nd*nu
    energy = np.where(good, body*body, 0.)
    def contrast(v):
        return _ratio((weights*v).sum(1), pairs)
    result['pair_raw'] = contrast(w)
    result['pair_negative_energy'] = _ratio((energy*(sign < 0)).sum(1), energy.sum(1))
    result['pair_count'] = _ratio(pairs, m*m)
    result[X[22]], result[T[22]] = contrast(x), contrast(alt)
    result[OK[22]] = enough & (pairs > 0)

    mask = good[:,:-2] & good[:,1:-1] & good[:,2:]
    triples = mask.sum(1)
    def recovery(v):
        terms = np.maximum(v[:,:-2], 0.)*(v[:,1:-1]-v[:,2:])
        return _ratio((mask*terms).sum(1), triples)
    result['triple_raw'], result['triple_rank'] = recovery(w), recovery(a)
    result['triple_count'] = triples/49.
    result[X[63]], result[T[63]] = recovery(x), recovery(alt)
    result[OK[63]] = enough & (triples > 0)
    matrix = np.column_stack([result[c] for c in COLUMNS])
    matrix[~enough] = 0.
    return matrix


def _personal(dates, bars, name):
    body, turnover = _grid(dates, bars, name)
    energy = body*body
    profiles = [np.zeros_like(body) for _ in range(5)]
    # At most 96*51 queries in one block; no dependence on the end of the series.
    previous = np.arange(-22,0)
    for start in range(11, len(dates), 96):
        stop = min(start+96, len(dates))
        day, slot = np.nonzero(turnover[start:stop] > 0.)
        day += start
        hist = day[:,None]+previous
        keep = hist >= 0
        if name == 'IRAO':
            after = dates.searchsorted(BREAK, side='right')
            keep &= (day[:,None] < after) | (hist >= after)
        hist = np.maximum(hist, 0)
        u = np.where(keep, turnover[hist, slot[:,None]], 0.)
        valid = (u > 0).sum(axis=1) >= 11
        if not valid.any():
            continue
        key = day[valid], slot[valid]
        values = _match(energy[key], turnover[key], energy[hist[valid], slot[valid,None]], u[valid])
        for grid, v in zip(profiles, values):
            grid[key] = v
    return _daily(body, *profiles)


def features(raw, bars_by_name):
    """Return one row per (ticker,u). The caller shifts completed u to forecast s."""
    if (not raw.index.equals(pd.RangeIndex(len(raw))) or raw.duplicated(['ticker','date']).any()
            or raw[['ticker','date']].isna().any().any()
            or not raw.date.dt.normalize().equals(raw.date)):
        raise ValueError('raw keys')
    if set(raw.ticker.unique()) != set(bars_by_name):
        raise ValueError('ticker inputs')
    out = np.zeros((len(raw), len(COLUMNS)))
    for name, group in raw.groupby('ticker', sort=False, observed=True):
        rows = group.sort_values('date')
        out[rows.index] = _personal(pd.DatetimeIndex(rows.date), bars_by_name[name], name)
    return pd.DataFrame(out, index=raw.index, columns=COLUMNS)
