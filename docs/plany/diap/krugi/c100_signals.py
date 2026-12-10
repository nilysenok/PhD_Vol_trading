"""C100 research signals from closed OHLCV bars; no file/network access.

Input must be sorted unique M10 bars of the project's 10:00--18:59 day.
Only vremya, open, high, low, close, volume are required. Existing indicator
columns are deliberately ignored: C100 uses simple ATR20, unlike ATR14 base.
signals returns decisions at bar close; execute shifts to actual next open.
"""
import numpy as np
import pandas as pd

NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
CENTRES = dict(zip(NAMES, (10, 5, 10, .1, 3., .1)))


def context(b):
    """Past-day levels, simple TR20 and complete day/slot volume history."""
    b = b.copy().reset_index(drop=True)
    b['den'] = pd.to_datetime(b.vremya).dt.normalize()
    if b.vremya.duplicated().any() or not b.vremya.is_monotonic_increasing:
        raise ValueError('Bars must be sorted and unique')
    dn = b.groupby('den', sort=True).agg(open=('open', 'first'), high=('high', 'max'),
        low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    prev = dn.close.shift()
    tr = pd.concat([dn.high-dn.low, (dn.high-prev).abs(), (dn.low-prev).abs()],axis=1).max(axis=1)
    tr = tr.where(prev.notna())
    h, l, c = dn.high.shift(), dn.low.shift(), dn.close.shift()
    p = (h+l+c)/3
    dn['R1'], dn['R2'], dn['R3'] = 2*p-l, p+h-l, h+2*(p-l)
    dn['atr20'] = tr.rolling(20,min_periods=20).mean().shift()
    dn['vol20'] = dn.volume.rolling(20,min_periods=20).median().shift()
    slot = pd.to_datetime(b.vremya).dt.hour*60 + pd.to_datetime(b.vremya).dt.minute
    table = pd.DataFrame({'den':b.den,'slot':slot,'v':b.volume}).pivot(index='den',columns='slot',values='v')
    median = table.rolling(20,min_periods=20).median().shift()
    med = np.array([median.at[d,s] for d,s in zip(b.den,slot)])
    return b, dn, med


def crossed(c, level):
    """Within-day crossing of two closed observations and their own levels."""
    out = np.zeros(len(c),bool)
    out[1:] = (c[:-1] <= level[:-1]) & (c[1:] > level[1:])
    return out


def first_event(events):
    """Keep the day's first event, even when execution hours reject it."""
    out = np.zeros(len(events),bool)
    found = np.flatnonzero(events)
    if len(found):
        out[found[0]] = True
    return out


def volume_blocks(b, level, target):
    """No splitting source bars; incomplete final block does not close."""
    out = np.zeros(len(b),bool)
    if not np.isfinite(target) or target <= 0:
        return out
    total, previous = 0., np.nan
    for i,(v,c) in enumerate(zip(b.volume,b.close)):
        total += v
        if total >= target:
            out[i] = previous <= level and c > level
            previous, total = c, 0.
    return out


def aged_level(dn, day, opening, lookback):
    """R2 of j from j-1; subsequent DAILY closes j+1..d-1 below it."""
    d = dn.index.get_loc(day)
    levels = []
    for j in range(max(0,d-lookback),d-1):
        level = dn.R2.iloc[j]
        if np.isfinite(level) and level > opening and (dn.close.iloc[j+1:d] < level).all():
            levels.append(level)
    return min(levels) if levels else np.nan


def profile_level(previous, bins):
    """Previous-day volume at typical-price buckets; lowest bucket wins tie."""
    if previous is None or previous.empty:
        return np.nan
    low, high = previous.low.min(), previous.high.max()
    if high <= low or previous.volume.sum() <= 0:
        return np.nan
    typical = (previous.high+previous.low+previous.close)/3
    bucket = np.minimum(bins-1,((typical-low)/(high-low)*bins).astype(int))
    weights = np.bincount(bucket,weights=previous.volume,minlength=bins)
    return low+(int(weights.argmax())+.5)*(high-low)/bins


def median_signal(b, atr, threshold):
    """Lower weighted median of close; VWAP uses typical price."""
    c, v = b.close.to_numpy(), b.volume.to_numpy()
    med = np.full(len(b),np.nan)
    for i in range(len(b)):
        order = np.argsort(c[:i+1],kind='stable')
        cum = np.cumsum(v[:i+1][order])
        if cum[-1] > 0:
            med[i] = c[order[np.searchsorted(cum,cum[-1]/2,side='left')]]
    typical = (b.high+b.low+b.close).to_numpy()/3
    denom = np.cumsum(v)
    vw = np.divide(np.cumsum(typical*v),denom,out=np.full(len(b),np.nan),where=denom>0)
    return crossed(c,med) & (vw-med >= threshold*atr)


def anchor_signal(b, med, multiple):
    """First slot-relative volume shock fixes today's only anchor."""
    c, v = b.close.to_numpy(), b.volume.to_numpy()
    found = np.flatnonzero(v > multiple*med)
    out = np.zeros(len(b),bool)
    if not len(found):
        return out
    a = found[0]
    typical = (b.high+b.low+b.close).to_numpy()/3
    den = np.cumsum(v[a:])
    vw = np.divide(np.cumsum(typical[a:]*v[a:]),den,out=np.full(len(den),np.nan),where=den>0)
    out[a:] = crossed(c[a:],vw)
    out[:a+2] = False
    out &= v>0
    return first_event(out)


def split_signal(b, atr, threshold):
    """Separate close-weighted VWAPs; both groups ready at t and t-1."""
    c, o, v = (b[k].to_numpy() for k in ('close','open','volume'))
    ready = np.ones(len(b),bool)
    means = []
    for mask in ((c>o)&(v>0),(c<o)&(v>0)):
        den = np.cumsum(np.where(mask,v,0))
        means.append(np.divide(np.cumsum(np.where(mask,c*v,0)),den,
            out=np.full(len(b),np.nan),where=den>0))
        ready &= np.cumsum(mask)>=3
    qualified = crossed(c,np.maximum(*means)) & ready & np.r_[False,ready[:-1]]
    qualified &= (means[0]-means[1] > threshold*atr) & (v>0)
    return first_event(qualified)


def signals(bary, name, parameter=None):
    """Return raw close-time events; execution applies hours/one entry/dividend."""
    if name not in NAMES:
        raise ValueError(name)
    parameter = CENTRES[name] if parameter is None else parameter
    b,dn,slot_med = context(bary)
    out = np.zeros(len(b),bool)
    groups = list(b.groupby('den',sort=True).indices.items())
    for group_number,(day,idx) in enumerate(groups):
        part = b.iloc[idx]
        c = part.close.to_numpy()
        atr = dn.at[day,'atr20']
        if name == 'S5-1':
            z = volume_blocks(part,dn.at[day,'R3'],dn.at[day,'vol20']/parameter)
        elif name == 'S5-2':
            level = aged_level(dn,day,part.open.iloc[0],int(parameter))
            z = first_event(crossed(c,np.full(len(c),level)) & (part.volume.to_numpy()>0))
        elif name == 'S5-3':
            d = dn.index.get_loc(day)
            previous = b.iloc[groups[group_number-1][1]] if d>0 else None
            poc = profile_level(previous,int(parameter))
            z = crossed(c,np.full(len(c),dn.at[day,'R1'])) & (c>poc)
            z &= d>0 and dn.close.iloc[max(0,d-1)] < poc
        elif name == 'S6-1':
            z = median_signal(part,atr,parameter)
        elif name == 'S6-2':
            z = anchor_signal(part,slot_med[idx],parameter)
        else:
            z = split_signal(part,atr,parameter)
        out[idx] = z & (part.volume.to_numpy()>0) & np.isfinite(atr)
    return out


def execute(bary, raw_signal, strategy):
    """One actual entry/day; next same-day open; dividend ban at actual entry.

    Clock exit on next trading day or first bar of the day following that
    day if no bar meets the exit clock. End-of-data remains marked to market.
    """
    b = bary.reset_index(drop=True)
    vr = pd.to_datetime(b.vremya)
    day = vr.dt.normalize().to_numpy()
    minute = (vr.dt.hour*60+vr.dt.minute).to_numpy()
    ban = b.get('zapret_div',pd.Series(False,index=b.index)).to_numpy(bool)
    groups = list(pd.Series(np.arange(len(b))).groupby(day,sort=True))
    position = np.zeros(len(b))
    until, used = 0, None
    clock = 630 if strategy=='S5' else 610
    for g,(date,indices) in enumerate(groups):
        for i in indices.to_numpy():
            if i+1>=len(b) or i<until or used==date:
                continue
            if not raw_signal[i] or not 660<=minute[i]<=1070:
                continue
            entry = i+1
            if day[entry]!=date or ban[entry]:
                continue
            exit_ = len(b)
            if g+1<len(groups):
                nxt = groups[g+1][1].to_numpy()
                eligible = nxt[minute[nxt]>=clock]
                if len(eligible):
                    exit_ = eligible[0]
                elif g+2<len(groups):
                    exit_ = groups[g+2][1].iloc[0]
            position[entry:exit_] = 1.
            until, used = exit_,date
    return position
