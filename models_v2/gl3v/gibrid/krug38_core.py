"""К41: групповой QLIKE масштаб фиксированной смеси."""
import numpy as np
import pandas as pd

RULES=('SIGN','TAIL','CROSS')


def predict(p,rule,control=False):
    p=p.reset_index(drop=True)
    f=(p.A+p.B)/2
    sign=(p.A>p.B).astype(float)
    tail=(abs(np.log(p.A/p.B))>np.log(2)).astype(float)
    cell={'SIGN':sign,'TAIL':tail,'CROSS':2*sign+tail}[rule]
    if control:cell=cell.groupby(p.ticker).shift(250)
    dates=pd.Index(p.tp.unique()).sort_values()
    end=dates.searchsorted(p.date,side='left')
    start=np.maximum(0,end-252)
    k=np.ones(len(p))
    ratio=p.rv/f
    for label in sorted(cell.dropna().unique()):
        rows=pd.DataFrame({'tp':p.tp,'ratio':ratio.where(cell.eq(label))})
        hist=rows.groupby('tp').ratio.agg(['sum','count']).reindex(dates,fill_value=0)
        prefix=np.vstack([np.zeros(2),hist[['sum','count']].to_numpy().cumsum(axis=0)])
        total,n=(prefix[end]-prefix[start]).T
        active=cell.eq(label)&(n>=170)
        k[active]=(total[active]+170)/(n[active]+170)
    return f*k


def prove_future(p,cutoff):
    other=p.copy()
    other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B']]*=7
    mask=p.date.le(cutoff)
    for rule in RULES:
        for control in (False,True):
            np.testing.assert_array_equal(predict(p,rule,control)[mask],predict(other,rule,control)[mask])
