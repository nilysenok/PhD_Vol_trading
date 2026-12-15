"""Past-session classification for the R10B diagnostic, with interval comparisons."""
import numpy as np
import pandas as pd
from intervals import Interval, log_square, sum_columns


def classify(sessions, bars, queries):
    days, query = map(pd.DatetimeIndex, (sessions, queries))
    if (days.hasnans or not days.is_unique or not days.is_monotonic_increasing
            or query.hasnans or not days.normalize().equals(days) or not query.normalize().equals(query)):
        raise ValueError('calendar')
    stamps = pd.DatetimeIndex(bars.timestamp)
    if stamps.hasnans or not stamps.is_unique or not stamps.is_monotonic_increasing:
        raise ValueError('bars')
    loc = days.searchsorted(query, side='left')-1
    d = pd.DatetimeIndex([days[j] if j>=0 else pd.NaT for j in loc])
    observed = d.dropna().unique().sort_values()
    result = pd.DataFrame(dict(date=query, d=d))
    day = stamps.normalize()
    ticks = (stamps-day).as_unit('ns').asi8
    slot, rem = np.divmod(ticks,600*10**9)
    idx = observed.get_indexer(day)
    mask = (idx>=0)&(slot>=60)&(slot<=110)&(rem==0)
    grid = np.full((len(observed),51,2),np.nan)
    seen = np.zeros(grid.shape[:2],dtype=bool)
    pos = idx[mask],slot[mask]-60
    seen[pos] = True
    grid[pos] = bars.loc[mask,['open','close']].to_numpy(float)
    valid = np.isfinite(grid).all(2)&(grid>0.).all(2)
    nonzero = valid & (grid[:,:,0]!=grid[:,:,1])
    reason = np.select([~seen.any(1),(seen&~valid).any(1),~seen[:,48:].any(1),~nonzero.any(1)],
                       ['no_day','invalid','no_late','zero'],default='ok')
    good = reason=='ok'
    z = np.zeros(len(observed),dtype=int)
    if good.any():
        x = np.where(valid[:,:,None], grid, 1.)[good]
        v = log_square(x[:,:,1],x[:,:,0])
        def total(cols):
            return sum_columns(Interval(v.lo[:,cols].T,v.hi[:,cols].T))
        early, late = total(slice(0,48)), total(slice(48,None))
        if not ((late.lo>early.hi)|(early.lo>late.hi)).all():
            raise ArithmeticError('energy comparison unresolved')
        z[good] = (late.lo>early.hi).astype(int)
    states = pd.DataFrame(dict(d=observed,reason=reason,Z=z))
    out = result.merge(states,on='d',how='left',validate='many_to_one')
    out.reason = out.reason.fillna('unknown')
    out['M'] = out.reason.ne('ok').astype(int)
    out['Z'] = out.Z.fillna(0).astype(int)
    if not (out.d.isna()|out.d.lt(out.date)).all():
        raise ValueError('current bar')
    return out
