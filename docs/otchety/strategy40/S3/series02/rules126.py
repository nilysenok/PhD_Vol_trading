"""Last completed dollar turnover and fraction orders on the original clock."""
from unittest.mock import patch
import numpy as np
import author70


def features(g):
    v = g['v']*g['c']
    known = np.arange(len(v))[:,None]
    end = known-1-(known%9!=0)
    past = np.maximum.accumulate(np.where(v>0,known,-1),axis=0)
    ix = np.where(end<0,-1,past[np.maximum(0,end[:,0])])
    ix[ix<end-8] = -1
    cap = np.where(ix>=0,np.minimum(1,.02*v[ix,np.arange(v.shape[1])]/1e6),0.)
    return dict(observed=ix,turnover=v,q=cap.round(12))


def plan(g):
    return {k:g['k']&g['right'] for k in 'ABCHG'}


def parts(g,k,x):
    w = np.zeros_like(g['c'],float)
    for j in range(w.shape[1]):
        entries = np.where(x['fills'][:,j]>0)[0]
        ends = np.r_[np.where(x['fills'][:,j]<0)[0],len(w)]
        orders = np.where(x['orders'][:,j]>0)[0]
        for i,z in zip(entries,ends):
            u = orders[np.searchsorted(orders,i)-1]
            amount = 0.
            for t in range(i,min(i+3,z)):
                last = t-1-(t%9!=0)
                if t>i:
                    if g['month'][t]!=g['month'][i] or not g['right'][t,j]:
                        break
                    if not g['k'][u:last+1,j].all() or (x['orders'][u:last+1,j]<0).any():
                        break
                if not np.isfinite(g['o'][t,j]):
                    continue
                q = g['q'][t,j]
                if k=='H':
                    amount += 1/3
                elif t==i or k=='A':
                    amount = min(1.,amount+q)
                elif q>=round(1-amount,12) and g['c'][last,j]>g['c'][u,j]:
                    amount = 1.
                w[t:z,j] = amount
                if amount==1:
                    break
    return w


def execute(g,k,delays,target):
    args = (g['o'],g['k'],g['right'],g['month'],*delays)
    if k in 'ABH':
        x = author70.execute(*args)
        return x,parts(g,k,x)
    partial = np.zeros_like(g['k'])
    begun = {}
    class Sales(author70._Queue):
        def opening(self,i,p,right,fills):
            for j,first in begun.items():
                if k=='C' and i==first+1 and g['q'][i,j]>=.5:
                    self.sell_at[j] = i
            for j in np.flatnonzero(self.held & (self.sell_at>=0) & (i>=self.sell_at) &
                                    np.isfinite(p) & right):
                if j not in begun:
                    begun[j] = i
                    self.sell_at[j] = i+2
            super().opening(i,p,right,fills)
            for j in list(begun):
                if not self.held[j]:
                    del begun[j]
                else:
                    partial[i,j] = True
    with patch.object(author70,'_Queue',Sales):
        x = author70.execute(*args)
    return x,x['held']-partial*.5
