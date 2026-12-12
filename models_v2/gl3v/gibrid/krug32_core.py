"""К35: зрелая ведущая ошибка h1."""
import numpy as np
import pandas as pd
from .krug31_core import jensen

LAYERS=('ob22','ind22','trend')


def mean_signal(p,window,minimum,pooled=True):
    out=np.zeros(len(p))
    valid=np.zeros(len(p),dtype=bool)
    groups=[(None,p)] if pooled else list(p.groupby('ticker',sort=False))
    for _,g in groups:
        hist=g.loc[g.lead_tp.notna()].groupby('lead_tp').lead_u.agg(['sum','count']).sort_index()
        end=hist.index.searchsorted(g.date,side='left')
        start=np.maximum(0,end-window)
        prefix=np.vstack([np.zeros(2),hist[['sum','count']].to_numpy().cumsum(axis=0)])
        total,n=(prefix[end]-prefix[start]).T
        active=n>=minimum
        value=np.divide(total,n,out=np.zeros(len(g)),where=n>0)
        if not pooled:
            shrink=np.minimum(n,170)
            value*=shrink/(shrink+170)
        out[g.index[active]]=value[active]
        valid[g.index[active]]=True
    return out,valid


def signals(p):
    common,good=mean_signal(p,22,170)
    long,goodlong=mean_signal(p,252,170)
    individual,_=mean_signal(p,22,10,False)
    return dict(ob22=common,ind22=individual,trend=np.where(good & goodlong,common-long,0))


def forecasts(p):
    p=p.sort_values(['ticker','date']).reset_index(drop=True).copy()
    p['G28']=p.f
    if 'lead_u' not in p:
        for layer in LAYERS:
            p[f's_{layer}']=0.
            for suffix in ('','_k'):
                p[f'k_{layer}{suffix}']=1.
                p[f'G32_{layer}{suffix}']=p.f
        return p
    for layer,s in signals(p).items():
        p[f's_{layer}']=s
        ctrl=pd.Series(s,index=p.index).groupby(p.ticker).shift(250).fillna(0).to_numpy()
        for suffix,signal in [('',s),('_k',ctrl)]:
            b=p.f.to_numpy()*np.exp(signal)
            k=jensen(p,b)
            p[f'k_{layer}{suffix}']=k
            p[f'G32_{layer}{suffix}']=b*k
    return p


def prove_future(p,cutoff):
    original=forecasts(p)
    other=p.copy()
    other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),'f']*=7
    if 'lead_u' in other:
        other.loc[other.lead_tp.ge(cutoff),'lead_u']+=2
    altered=forecasts(other)
    cols=['G28']+[f'G32_{s}{k}' for s in LAYERS for k in ('','_k')]
    mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
