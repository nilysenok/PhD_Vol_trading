from unittest.mock import patch
import numpy as np
import author70


def features(g):
    a = g['c']
    fall,safe = (np.zeros_like(a,bool) for _ in range(2))
    peak = np.full_like(a,np.inf)
    for j in range(a.shape[1]):
        t = np.flatnonzero(np.isfinite(a[:,j]))
        if len(t)<9:
            continue
        if len(t)==9:
            peak[t[8],j] = a[t,j].max()
            continue
        c = a[t,j]
        w = np.lib.stride_tricks.sliding_window_view(c,10)
        fall[t[9:],j] = w[:,-1]<w[:,0]
        safe[t[9:],j] = w[:,-1]>w[:,:9].min(1)
        peak[t[9:],j] = w[:,1:].max(1)
        peak[t[8],j] = c[:9].max()
    return dict(fall=fall,safe=safe,peak=peak)


def plan(g):
    return dict.fromkeys('ABCHG',g['k']&g['right'])


def execute(g,key,delays,target):
    n,m = target.shape
    lock = np.zeros(m,bool)
    partial = np.zeros((n,m),bool)
    events = np.zeros((n,3,m),np.int16)
    due,watch,born = (np.full(m,-1,int) for _ in range(3))
    submitted = np.zeros_like(target)
    class Sell(author70._Queue):
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            watch[fills!=0] = due[fills!=0] = -1
            if t:
                partial[t] = partial[t-1]&self.held
            partial[t] |= (due>=0)&(due<=t)&np.isfinite(p)

        def close(self,i,valid,state,right,entry,exit_,orders):
            lock[~g['k'][i]] = False
            st = state&(~lock|self.held)
            old = self.held&state&valid&(self.sell_at<0)&(due<0)&g['fall'][i]
            old &= snapshots[i]
            end = i//9*9-1
            prev = slice(end-8,end+1)
            applicants = np.zeros(m,bool)
            if end>=8 and g['month'][i]==g['month'][end]:
                applicants = submitted[prev].any(0)&g['k'][end]&right
            for j in np.flatnonzero(watch>=0):
                p = watch[j]
                if not state[j]:
                    watch[j] = -1
                elif key=='C' and valid[j] and not g['k'][end,p] and g['safe'][i,j]:
                    watch[j] = self.sell_at[j] = -1
                    lock[j] = False
                    events[i,2,j] = 1
                elif (key=='B' and valid[j] and partial[end,j] and snapshots[end,p]
                      and target[end,p]
                      and g['c'][end,p]>=g['peak'][born[j],p] and self.sell_at[j]<0):
                    lock[j] = True
                    events[i,1,j] = 1
                    st[j] = False
                    watch[j] = -1
            for j in np.flatnonzero(old):
                other = np.flatnonzero(applicants&(np.arange(m)!=j))
                if key not in 'HG' and not len(other):
                    continue
                p = -1 if key in 'HG' else other[0]
                if p>=0:
                    born[j] = end-8+np.flatnonzero(submitted[prev,p])[-1]
                events[i,0,j] = p+2
                if key in 'BC':
                    watch[j] = p
                if key in 'BG':
                    due[j] = i+exit_+int(i%9!=8)
                else:
                    lock[j],st[j] = True,False
                break
            super().close(i,valid,st,right,entry,exit_,orders)
            submitted[i] = orders>0
    snapshots = np.zeros_like(target)
    class Tape(Sell):
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            snapshots[t] = self.held
    with patch.object(author70,'_Queue',Tape):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held']-partial*.5
