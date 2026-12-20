import numpy as np
import pandas as pd
from rules96 import evaluate


def core(t,h,l,c,v,k):
    n = len(t)
    valid = dict(A=np.ones(n,bool),B=np.zeros(n,bool),C=np.zeros(n,bool))
    out = {}
    start = np.maximum.accumulate(np.where(k,0,np.arange(n)+1))
    take = (np.arange(n)[:,None]-np.arange(17,-1,-1))
    prices = c[take]
    order = np.argsort(prices,axis=1)
    sorted_p = np.take_along_axis(prices,order,axis=1)
    valid['A'] = ((take<start[:,None])|(v[take]>0)).all(1)
    low = pd.Series(l).rolling(9).min()
    rising = (low>low.shift(9)).to_numpy()
    valid['B'] = pd.Series(v).rolling(27).min().to_numpy()>0
    days = pd.Series(np.arange(n),index=t).reindex(np.arange((t[-1]//9+1)*9)).to_numpy().reshape(-1,9)
    full = np.flatnonzero(np.isfinite(days).all(1))
    for suffix,q in [('',v),('2',np.ones(n))]:
        weight = np.take_along_axis(q[take]*(take>=start[:,None]),order,axis=1)
        running = weight.cumsum(1)
        median = sorted_p[np.arange(n),(running>=running[:,[-1]]/2).argmax(1)]
        out['A'+suffix] = c>median
        flow = pd.Series(q)*np.sign(pd.Series(c).diff())/pd.Series(q).shift().rolling(9).mean()
        down = flow.rolling(9).sum().diff(9)<-1e-10
        out['B'+suffix] = ~(rising&down.to_numpy())
        mark = np.zeros(len(days))
        safe = np.zeros(len(days),bool)
        for i in range(4,len(full)):
            seq = days[full[i-4:i+1]].astype(int).ravel()
            bottom,top = min(l[seq]),max(h[seq])
            field = np.zeros(45,int)
            if top>bottom:
                field = np.minimum(4,(5*(c[seq]-bottom)/(top-bottom)).astype(int))
            modal = np.bincount(field,weights=q[seq],minlength=5).argmax()
            interval = slice(full[i]+1,full[i+1]+1 if i+1<len(full) else len(days))
            mark[interval] = bottom+(modal+.5)*(top-bottom)/5
            safe[interval] = min(v[seq])>0
        level = mark[t//9]
        out['C'+suffix] = (np.roll(c,1)<=level)&(level<c)
        valid['C'] = safe[t//9]
    return out,valid


def plan(f,g):
    return evaluate(g,core,False)
