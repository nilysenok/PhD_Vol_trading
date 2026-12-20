"""Reschedule a sale only after its decision. No hypothetical limit-price fills."""
from unittest.mock import patch
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
import author70


def features(g):
    c = g['c']
    r = np.log(g['h']/g['l'])
    split = np.zeros_like(c,bool)
    best = np.full_like(c,-1,int)
    for j in range(c.shape[1]):
        t = np.flatnonzero(np.isfinite(c[:,j]))
        price = c[t,j]
        split[t[20:],j] = r[t[20:],j]>np.median(win(r[t[:-1],j],20),axis=1)
        typical = np.full((len(c)//9,9),np.nan)
        for h in range(9):
            use = t[t%9==h]
            x = np.searchsorted(use//9,np.arange(len(c)//9))-20
            if len(use)>=20:
                typical[x>=0,h] = np.median(win(r[use,j],20),axis=1)[x[x>=0]]
        want = np.where(np.isfinite(typical).all(1),typical.argmin(1),-1)
        best[t[9:],j] = np.where(price[9:]<=price[:-9]*.98,-1,want[t[9:]//9])
    return split,best


def execute(g,k,events,delays):
    split,best = events
    half = np.zeros_like(g['k'])
    trace = np.full_like(g['c'],-1,int)
    pending = {}
    part = set()

    class Sales(author70._Queue):
        def close(self,idx,valid,state,right,entry,exit_,orders):
            super().close(idx,valid,state,right,entry,exit_,orders)
            for j in np.flatnonzero(orders<0):
                if right[j]:
                    pending[j] = (idx,int(self.sell_at[j]))

        def change_right(self,idx,old,new,last_state,new_month,entry,exit_,k0):
            for j in list(pending):
                if not new[j]:
                    del pending[j]
            super().change_right(idx,old,new,last_state,new_month,entry,exit_,k0)

        def opening(self,idx,price,right,fills):
            for j,(u,start) in pending.items():
                if idx<start:
                    continue
                trace[idx,j] = u
                if k=='A' and idx<start+2 and not (price[j]>=.997*g['c'][u,j]):
                    self.sell_at[j] = idx+1
                if k=='B' and idx==start and split[u,j]:
                    if np.isfinite(price[j]):
                        part.add(j)
                    self.sell_at[j] = idx+1
                if k=='C' and best[u,j]>=0 and idx==start:
                    self.sell_at[j] = start+(best[u,j]-start)%9
            super().opening(idx,price,right,fills)
            if pending or part:
                for j in np.flatnonzero(fills<0):
                    pending.pop(j,None)
                    part.discard(j)
                if part:
                    half[idx,list(part)] = True
    with patch.object(author70,'_Queue',Sales):
        result = author70.execute(g['o'],g['k'],g['right'],g['month'],*delays)
    return result,result['held']-half*.5,trace
