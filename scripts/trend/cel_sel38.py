"""Parameterised round38 gate; round37 functions remain unchanged."""
import numpy as np
import cel_dannye as D
import cel_metr as M
import cel_sel4 as S4
import cel_sel37 as S37

def params(pt):
    w=getattr(pt,'wp_win',252)
    p=getattr(pt,'wp_level_pct',50)
    if w not in (126,252,504) or p not in (45,50,55,60): raise ValueError((w,p))
    return w,p

def wp_values(series,f,pt):
    w,_=params(pt)
    out=np.full(M.NT,np.nan)
    for j,t in enumerate(D.TICKERS):
        if t not in series: continue
        days,long,up=series[t]
        i=S4.before(days,f)
        lo=max(0,i-w+1)
        live=long[lo:i+1]
        if live.sum()>=20: out[j]=up[lo:i+1][live].mean()
    return out

def wp_ok(v,pt):
    return np.isfinite(v)&(v>=params(pt)[1]/100)

# No new cache: every series is rebuilt on its supplied raw/dv/exd market.
# Base-signal caches are the pre-existing per-market Bundle caches.
wp_series=S37.wp_series
