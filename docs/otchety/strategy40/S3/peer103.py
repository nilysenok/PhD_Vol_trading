import numpy as np
import pandas as pd


def plan(f,g):
    out = {k:np.zeros_like(g['k']) for k in ('A','B','C','A2','B2','C2')}
    for j,close in enumerate(g['c'].T):
        y = pd.Series(close).dropna()
        direction = (y+y.shift(3))/2-(y.shift(6)+y.shift(9))/2
        ok = direction>1e-10
        out['A2'][y.index,j] = ok&direction.shift().notna()
        out['A'][y.index,j] = ok&ok.shift(fill_value=False)
        out['B2'][y.index,j] = y.diff(18)>1e-10
        out['B'][y.index,j] = (y.diff(18)>1e-10)&(y.shift()-y.shift(18)>1e-10)
        day = pd.DataFrame(close.reshape(-1,9))
        x = day.dropna()[8]
        data = np.column_stack([x.shift(i) for i in range(4,-1,-1)])
        q = []
        for mask in [np.ones(5,bool)]+[np.arange(5)!=i for i in range(5)]:
            times = np.arange(5)[mask]
            values = data[:,mask]
            q.append(((values-values.mean(1,keepdims=True))*times).sum(1)>1e-10)
        for k,m in [('C2',q[0]),('C',np.all(q,axis=0))]:
            prior = pd.Series(np.where(m,1,0),index=x.index).reindex(day.index).ffill().shift().fillna(0)
            out[k][:,j] = np.repeat(prior.to_numpy()>0,9)&np.isfinite(close)
    return {},out
