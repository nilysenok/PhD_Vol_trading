import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
import pandas as pd


def one(t,c,k,month):
    d = t//9
    votes = np.column_stack((k,np.r_[np.zeros(9,bool),c[9:]>c[:-9]],
                np.r_[np.zeros(27,bool),c[27:]>np.median(win(c[:-1],27),1)]))
    final = np.flatnonzero(np.r_[d[1:]!=d[:-1],True])
    x,y = final[:-1],final[1:]
    valid = (x>=27)&(c[x]!=c[y])
    x,y = x[valid],y[valid]
    correct = votes[x]==(c[y]>c[x])[:,None]
    lone = votes[x]!=(votes[x].sum(1)>=2)[:,None]
    score = np.vstack([np.zeros(3),np.cumsum(np.where(correct,1,-1)*lone,axis=0)])
    a = np.exp(score/8)
    counts = pd.DataFrame(correct).rolling(63,min_periods=1).sum().to_numpy()
    b = np.vstack([np.ones(3),counts+1])
    cost = (~correct)*abs(np.log(c[y]/c[x]))[:,None]
    loss = np.vstack([np.zeros(3),cost.cumsum(0)])
    pick = (loss<=loss.min(1,keepdims=True)+1e-12).argmax(1)
    first = np.maximum.accumulate(np.where(np.r_[True,month[1:]!=month[:-1]],np.arange(len(month)),0))
    amount = {'U':votes.mean(1)}
    accept = {}
    for lag,suffix in [(0,''),(1,'2')]:
        prior = (d-lag).clip(min=0)
        q = np.searchsorted(d[y],prior)
        for label,z in [('A',a),('B',b)]:
            v = z[q]
            amount[label+suffix] = np.minimum(1,(v*votes).sum(1)/v.sum(1))
        choice = pick[np.searchsorted(d[y],first[prior])]
        accept['C'+suffix] = votes[np.arange(len(t)),choice]
    for v in amount.values():
        v[(~k)|(np.arange(len(k))<27)] = 1.
    return amount,accept


def evaluate(g,fn):
    amount,gate = {},{}
    for j in range(g['o'].shape[1]):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        x,y = fn(t,g['c'][t,j],g['k'][t,j],g['month'][::9])
        for k,r in x.items():
            amount.setdefault(k,np.ones_like(g['o']))[t,j] = r
        for k,r in y.items():
            gate.setdefault(k,np.zeros_like(g['k']))[t,j] = r
    return amount,gate


def plan(f,g):
    return evaluate(g,one)
