"""K567. Completed-day path features. Caller lags the result on each personal clock."""
import numpy as np
import pandas as pd

from .halves562 import BREAK, _intervals

W = {
    5: ['circ_donors', 'circ_overlap', 'circ_flat_i', 'circ_flat_j', 'circ_dot',
        'circ_time_i', 'circ_time_j', 'circ_plus', 'circ_minus'],
    22: ['edge_donors', 'edge_points', 'edge_pairs', 'edge_plus', 'edge_dot',
         'edge_i2', 'edge_j2', 'edge_ii', 'edge_jj'],
    63: ['decay_triples', 'decay_size', 'decay_zeros', 'decay_mean', 'decay_first',
         'decay_last', 'decay_plus', 'decay_left', 'decay_right', 'decay_linear'],
}
X = {5: 'circulation', 22: 'energy_direction', 63: 'peer_decay'}
OK = {k: f'path{k}_ready' for k in W}
T = {5: 'circ_reverse', 22: 'edge_lag', 63: 'peer_stable'}
_BLOCK = {k: W[k] + [X[k], T[k], OK[k]] for k in W}
COLUMNS = sum(_BLOCK.values(), [])
_STEP = pd.Timedelta(minutes=10).value


def _divide(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)


def _sum(x):
    # Extra slots first observed later must not change floating-point grouping.
    if x.dtype.kind == 'f' and x.shape[-1]:
        return np.cumsum(x, axis=-1)[..., -1]
    return x.sum(axis=-1)


def _collect(mask, columns, scale=16.):
    """Average over qualifying donors or triples, preserving zero fallback."""
    count = _sum(mask)
    values = [_divide(_sum(np.where(mask, c, 0.)), count) for c in columns]
    result = np.column_stack([count / scale, *values, count >= 2])
    result[count < 2] = 0.
    return result


def _normalize(r, mask, n, rank):
    r = np.where(mask, r, 0.)
    net = _sum(r)
    coherence = _divide(net, np.sqrt(n * _sum(r*r)))
    flat = (np.where(mask, r, np.inf).min(-1) >= np.where(mask, r, -np.inf).max(-1))
    v = np.where(mask & ~flat[..., None], r - _divide(net, n)[..., None], 0.)
    a = _divide(v, _sum(abs(v))[..., None])
    return a, flat, _divide(_sum(abs(a)*rank), n-1), coherence


def _area(a, b):
    return _sum(b.cumsum(-1)*a - a.cumsum(-1)*b)


def _half(i, j, mask, m):
    n = _sum(mask)
    rank = mask.cumsum(-1)-1
    a, fi, ai, ei = _normalize(i, mask, n, rank)
    b, fj, aj, ej = _normalize(j, mask, n, rank)
    # Reverse only the shared slots. Missing slots stay missing in both paths.
    row, col, slot = np.nonzero(mask)
    rev = np.zeros_like(b)
    end = np.cumsum(n.ravel()).reshape(n.shape)
    mirror = end[row, col] - 1 - rank[row, col, slot]
    rev[row, col, slot] = b[row, col, slot[mirror]]
    values = [_divide(n, m), fi.astype(float), fj.astype(float), _sum(a*b), ai, aj,
              _area(a, b), _area(a, rev)]
    return n >= 4, ei, ej, values


def _circulation(i, j):
    valid = np.isfinite(i)
    count = _sum(valid)[..., None]
    m = count // 2
    rank = valid.cumsum(-1)
    common = valid & np.isfinite(j)
    first, ei, ej, e = _half(i, j, common & (rank <= m), m[..., 0])
    last, li, lj, l = _half(i, j, common & (rank > count-m), m[..., 0])
    cols = [(a+b)*.5 for a,b in zip(e,l)]
    return _collect(first & last, cols[:-2]+[ej*li+ei*lj, ej*li-ei*lj]+cols[-2:])


def _energy(i, j, prev_i, prev_j, p, q):
    mask = np.isfinite(i) & np.isfinite(j) & np.isfinite(prev_i) & np.isfinite(prev_j)
    edges = _sum(mask[..., p] & mask[..., q])
    eligible = edges >= 3
    energy = []
    for z in (i, j, prev_i, prev_j):
        v = np.where(mask, z*z, 0.)
        den = _sum(v)
        eligible &= den > 0.
        energy.append(_divide(v, den[..., None]))
    a, b = energy[0]-energy[2], energy[1]-energy[3]
    ap, aq = a[..., p], a[..., q]
    bp, bq = b[..., p], b[..., q]
    A, B = _sum(bp*aq), _sum(ap*bq)
    lag = _sum(energy[3][..., p]*aq) - _sum(ap*energy[3][..., q])
    return _collect(eligible, [_sum(mask), edges, A+B, _sum(a*b), _sum(a*a),
                                _sum(b*b), _sum(ap*aq), _sum(bp*bq), A-B, lag])


def _decay(j, abc):
    # The entire triple uses the same peers even if individual slots have more.
    s = np.sign(j)
    moments = [s[..., t] for t in abc]
    ok = np.isfinite(moments[0]) & np.isfinite(moments[1]) & np.isfinite(moments[2])
    n = ok.sum(axis=1)
    cc, flat = [], np.zeros_like(n)
    for v in moments:
        a = np.where(ok, v, 0.)
        flat += (ok & (v == 0)).sum(axis=1)
        cc.append(_divide(a.sum(axis=1)**2 - (a*a).sum(axis=1), n*(n-1)))
    l, m, r = [np.maximum(c, 0.) for c in cc]
    dl, dm, dr = 1.-l, 1.-m, 1.-r
    first, last = (l*l-l)*dm*dr, dl*dm*(r*r-r)
    return _collect(n >= 3, [n/16., _divide(flat, 3*n), sum(cc)/3., l, r, first+last,
                             abs(l-m), abs(m-r), l*dm*dr-dl*dm*r, first-last, l*m*r], 1.)


def features(raw, bars_by_name):
    """Rows are keyed by ticker and u. Only P22 uses the previous personal d."""
    if (not raw.index.equals(pd.RangeIndex(len(raw))) or raw.duplicated(['ticker','date']).any()
            or raw[['ticker','date']].isna().any().any()
            or not raw.date.dt.normalize().equals(raw.date)):
        raise ValueError('raw keys')
    names = sorted(raw.ticker.unique())
    if set(names) != set(bars_by_name):
        raise ValueError('ticker inputs')
    out = pd.DataFrame(0., index=raw.index, columns=COLUMNS)
    for bars in bars_by_name.values():
        stamps = pd.DatetimeIndex(bars.timestamp)
        if ((stamps-stamps.normalize()).as_unit('ns').asi8 % _STEP).any():
            raise ValueError('off-grid A558 timestamp')
    if len(names) < 3:
        return out
    panel = pd.concat({name:_intervals(bars_by_name[name]) for name in names}, axis=1).sort_index()
    if panel.empty:
        return out
    starts = panel.index.get_level_values('begin')
    days = starts.normalize()
    dates = pd.DatetimeIndex(raw.date.unique()).sort_values()
    # A558 uses ten-minute wall-clock stamps. No future-dependent axis.
    slot = (starts-days).as_unit('ns').asi8 // _STEP
    links = (slice(None, -1), slice(1, None))
    triples = (slice(None, -2), slice(1, -1), slice(2, None))
    # Extra all-missing day at -1 supplies the cold start. Edges use actual times.
    cube = np.full((len(dates)+1, len(names), 144), np.nan)
    day = dates.get_indexer(days)
    use = day >= 0
    cube[day[use], :, slot[use]] = panel.to_numpy()[use]
    if 'IRAO' in names and BREAK in dates:
        cube[dates.get_loc(BREAK), names.index('IRAO')] = np.nan
    offsets = {k: out.columns.get_indexer(cols) for k,cols in _BLOCK.items()}
    for own, name in enumerate(names):
        rows = raw.loc[raw.ticker.eq(name)].sort_values('date')
        u = dates.get_indexer(rows.date)
        d = np.r_[-1, u[:-1]]
        peers = np.flatnonzero(np.arange(len(names)) != own)
        for start in range(0, len(rows), 96):
            block = slice(start, start+96)
            ix = rows.index.to_numpy()[block]
            now, prev = u[block], d[block]
            i, j = cube[now, own, None, :], cube[now[:,None], peers]
            p5 = _circulation(i,j)
            p22 = _energy(i,j,cube[prev, own, None, :],cube[prev[:,None], peers],*links)
            p63 = _decay(j, triples)
            if name == 'IRAO':
                p63[dates[now] == BREAK] = 0.
            for k, values in ((5,p5), (22,p22), (63,p63)):
                out.iloc[ix, offsets[k]] = values
    return out
