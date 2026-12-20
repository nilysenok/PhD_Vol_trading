import numpy as np
from unittest.mock import patch
import author70


def features(g):
    shape = g['o'].shape
    broken = np.full(shape,len(g['o']))
    friction = np.full(shape,np.nan)
    for j in range(shape[1]):
        t = np.flatnonzero(np.isfinite(g['c'][:,j]))
        c = g['c'][t,j]
        w = abs(g['o'][t,j]/c-1)
        if len(t)<9:
            continue
        friction[t[8:],j] = np.round(np.lib.stride_tricks.sliding_window_view(w,9).mean(1)+.001,12)
        age = shape[0]
        for p in range(9,len(t)):
            age = min(age,t[p]) if c[p]<c[p-9] else shape[0]
            broken[t[p],j] = age
        ix = np.maximum.accumulate(np.where(np.isfinite(g['c'][:,j]),np.arange(shape[0]),0))
        friction[:,j] = friction[ix,j]
        broken[:,j] = broken[ix,j]
    return dict(broken=broken,friction=friction)


def plan(g):
    return dict.fromkeys('ABCHGJ',g['k']&g['right'])


def execute(g,key,delays,target):
    n,m = target.shape
    later = np.zeros(m,bool)
    fresh = np.zeros(m,bool)
    events = np.zeros((n,3,m),bool)
    class Transfer(author70._Queue):
        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            group = self.held&old&~new&g['k'][t-1]&(self.sell_at<0)
            end = self.held&later
            self.first = -1
            later[:] = fresh[:] = False
            if group.sum()>1 and (new&~old).sum()>1 and key!='H':
                events[t,0] = group
                a = np.flatnonzero(group)
                if key in 'ABG':
                    first = a[np.argmin(g['broken'][t-1,a])] if key=='A' else a[0]
                    later[:] = group
                    later[first] = False
                    if key=='B':
                        fresh[:] = new&~old
                else:
                    cost = g['friction'][t-1,a]
                    if np.isfinite(cost).all():
                        later[a[np.argmin(cost if key=='C' else -cost)]] = True
                events[t,1] = later
            super().change_right(t,old|end,(new|later)&~end,last,new_month,entry,exit_,k0)

        def opening(self,t,p,right,fills):
            before = self.buy_at==t
            super().opening(t,p,right,fills)
            later[:] &= self.held
            events[t,2] = before&np.isfinite(p)&~self.held&right
            if (fresh&(fills>0)).any():
                self.first = t

        first = -1
        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            if key=='B' and fresh.any():
                if self.first>=0 and self.first<=i:
                    fresh[:] = False
                    self.first = -1
                else:
                    ready = fresh&~self.held&st
                    if (fresh&(self.buy_at>=0)&st).any() or self.first>=0:
                        st[ready&(self.buy_at<0)] = False
                    else:
                        st[np.flatnonzero(ready&valid)[1:]] = False
            keep = later & g['k'][i] & (key in 'CJ' or fresh.any())
            super().close(i,valid,st|keep,right|keep,entry,exit_,orders)
    with patch.object(author70,'_Queue',Transfer):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held'].astype(float)
