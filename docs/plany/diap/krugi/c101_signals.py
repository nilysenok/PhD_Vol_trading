"""C101 research events; 124a31a0d defines all formulas before calculation.

Only closed OHLCV bars are used. The C100 ATR20/context and executor are
reused. Existing ATR14/VWAP columns do not determine these new events.
Exactly one potential positive-volume event per day, including before hours.
"""
import json
import numpy as np
import pandas as pd
from c100_signals import context, crossed, first_event, execute

PARAMETERS_JSON = '''{"version": 1, "centres": {
"S5-1": 0.15, "S5-2": 0.10, "S5-3": 0.0,
"S6-1": 0.02, "S6-2": 0.10, "S6-3": 0.005}}'''
DESCRIPTIONS = json.loads(PARAMETERS_JSON)
CENTRES = DESCRIPTIONS['centres']
NAMES = tuple(CENTRES)


def corridor(daily):
    """All three levels of day d use HLC of d-1; historical ATR stays historical."""
    h, l, c = daily.high.shift(), daily.low.shift(), daily.close.shift()
    pivot = (h+l+c)/3
    bc = (h+l)/2
    tc = 2*pivot-bc
    lower, upper = np.minimum(bc,tc), np.maximum(bc,tc)
    migration = (lower-upper.shift())/daily.atr20.where(daily.atr20>0)
    return pd.DataFrame({'pivot':pivot,'lower':lower,'upper':upper,
        'migration':migration,'previous_migration':migration.shift()},index=daily.index)


def positive_volume(b):
    return np.maximum(b.volume.to_numpy(float),0.)


def upcross(values, threshold):
    return crossed(values,np.full(len(values),threshold))


def accepted_corridor(close, volume, lower, upper, normalizer, threshold):
    """Arm at first I>=q; the arming bar cannot enter. Down escape cancels."""
    out = np.zeros(len(close),bool)
    if lower>=upper:
        return out
    accumulated, armed = 0.,False
    for i,(c,v) in enumerate(zip(close,volume)):
        if v<=0:
            continue
        if armed:
            if c<lower:
                break
            if c>upper:
                out[i]=True
                break
        else:
            if lower<=c<=upper:
                accumulated+=v
            if accumulated/normalizer>=threshold:
                armed=True
    return out


def prefix_halves(price, volume):
    """Repartition each completed prefix at half its own observed volume.

    Only the boundary bar's weight splits, at that bar's same typical price.
    Zero-volume observations do not alter the value or move volume boundary.
    """
    cumulative = np.cumsum(volume)
    weighted = np.cumsum(price*volume)
    difference = np.full(len(price),np.nan)
    for i,total in enumerate(cumulative):
        if total<=0:
            continue
        half = total/2
        boundary = np.searchsorted(cumulative[:i+1],half,side='left')
        before = cumulative[boundary-1] if boundary else 0.
        early = (weighted[boundary-1] if boundary else 0.)+(half-before)*price[boundary]
        difference[i] = (weighted[i]-2*early)/half
    return difference


def vwap_features(b, atr, normalizer, name):
    """Causal area, moving prefix halves, or current-centred clipped moment."""
    price = (b.high+b.low+b.close).to_numpy(float)/3
    volume = positive_volume(b)
    den = np.cumsum(volume)
    w = np.divide(np.cumsum(price*volume),den,
        out=np.full(len(b),np.nan),where=den>0)
    if name=='S6-1':
        contribution = np.where(volume>0,np.clip((b.close.to_numpy()-w)/atr,-1,1)*volume,0.)
        return np.cumsum(contribution)/normalizer
    if name=='S6-2':
        return prefix_halves(price,volume)/atr
    out = np.full(len(b),np.nan)
    for i in range(len(b)):
        if den[i]>0:
            residual = np.clip((price[:i+1]-w[i])/atr,-1,1)
            out[i]=np.dot(volume[:i+1],residual**3)/den[i]
    return out


def daily_event(part, daily_row, levels, name, threshold):
    """Create the only potential event; downstream execution cannot rearm it."""
    close, v = part.close.to_numpy(),positive_volume(part)
    atr, q0 = daily_row.atr20,daily_row.vol20
    if not (np.isfinite(atr) and atr>0 and np.isfinite(q0) and q0>0):
        return np.zeros(len(part),bool)
    if name=='S5-1':
        balance = np.cumsum(v*np.sign(close-levels.pivot))/q0
        raw = upcross(balance,threshold)
    elif name=='S5-2':
        raw = accepted_corridor(close,v,levels.lower,levels.upper,q0,threshold)
    elif name=='S5-3':
        raw = np.zeros(len(part),bool)
        if levels.previous_migration<=threshold<levels.migration:
            minute = part.vremya.dt.hour*60+part.vremya.dt.minute
            raw = (minute.to_numpy()>=660)&(minute.to_numpy()<=1070)
    else:
        feature = vwap_features(part,atr,q0,name)
        ready = np.cumsum(v>0)>=6
        raw = upcross(feature,threshold)&ready&np.r_[False,ready[:-1]]
    return first_event(raw&(v>0))


def signals(bary, name, parameter=None):
    """OHLCV+vremya in; bool array at close out; no file/network access."""
    if name not in NAMES:
        raise ValueError(name)
    threshold = CENTRES[name] if parameter is None else parameter
    source = bary.copy()
    source['volume']=source.volume.clip(lower=0)
    b,daily,_ = context(source)
    levels = corridor(daily)
    out = np.zeros(len(b),bool)
    for day,idx in b.groupby('den',sort=True).indices.items():
        out[idx]=daily_event(b.iloc[idx],daily.loc[day],levels.loc[day],name,threshold)
    return out
