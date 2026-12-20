from unittest.mock import patch
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
import author70


def price(g):
    n,m = g['o'].shape
    size = np.ones((n,m))
    high = np.full((n,m),np.nan)
    for j in range(m):
        t = np.flatnonzero(np.isfinite(g['o'][:,j]))
        high[t[1:],j] = g['h'][t[:-1],j]
        for h in range(9):
            u = np.arange(h,n,9)
            ix = u[1+(h<8)+u<n]
            target = ix+1+(h<8)
            ret = np.log(g['o'][target,j]/g['c'][ix,j])
            full = np.isfinite(ret)
            if full.sum()<63:
                continue
            rms = np.sqrt(np.square(win(ret[full],63)).mean(1))
            p = np.searchsorted(target[full]//9,u//9)-63
            size[u[p>=0],j] = .003/np.maximum(.003,rms[p[p>=0]])
    return size,high


def limit(g,previous,delays):
    amount = np.zeros_like(g['o'])
    marks = np.zeros_like(g['k'])
    start = {}

    class Conditional(author70._Queue):
        def close(self,i,valid,state,right,entry,exit_,orders):
            for j,(when,cap) in list(start.items()):
                if (not state[j] or not right[j] or (i>=when and valid[j] and
                        g['l'][i,j]>cap and g['c'][i,j]>previous[i,j])):
                    start.pop(j)
            super().close(i,valid,state,right,entry,exit_,orders)
            for j in start:
                if orders[j]>0:
                    orders[j] = 0
                    self.buy_at[j] = -1
            q = np.where(orders>0)[0]
            t = self.buy_at[q]
            ok = t<len(amount)
            amount[t[ok],q[ok]] = 1.003*g['c'][i,q[ok]]

        def change_right(self,idx,old,new,last,new_month,entry,exit_,k0):
            if new_month:
                start.clear()
            super().change_right(idx,old,new,last,new_month,entry,exit_,k0)

        def opening(self,i,p,right,fills):
            for j in np.flatnonzero((self.buy_at==i)&(p>amount[i])):
                start[j] = (i,p[j])
                self.buy_at[j] = -1
                marks[i,j] = True
            super().opening(i,p,right,fills)
    with patch.object(author70,'_Queue',Conditional):
        x = author70.execute(g['o'],g['k'],g['right'],g['month'],*delays)
    return x,marks


def split(g,x):
    held = x['held']
    w = held.astype(float)*.5
    i,j = np.where(x['fills']>0)
    t = i+1
    t,j = t[t<len(w)],j[t<len(w)]
    known = np.where(t%9==0,t-1,t-2)
    valid = (held[t,j]&np.isfinite(g['o'][t,j])&g['right'][t,j]&g['k'][known,j]
             &(g['month'][t]==g['month'][t-1]))
    add = np.zeros_like(held)
    add[t[valid],j[valid]] = True
    when = np.arange(len(held))[:,None]+1
    return w+.5*(np.maximum.accumulate(when*add,axis=0)>np.maximum.accumulate(when*~held,axis=0))
