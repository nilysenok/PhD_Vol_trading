import numpy as np
from unittest.mock import patch
import author70


def features(g):
    from rules142 import features as rate
    f = rate(g)
    x = g['hh'].round(12)
    full = g['fresh']
    c = g['day']
    ret = np.full_like(c,np.nan)
    ret[1:] = np.where(full[1:]&full[:-1],c[1:]/c[:-1],np.nan)
    med = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan for v in ret])
    up = ret>=med[:,None]
    down = ret<med[:,None]
    for key in 'CJR':
        seat = np.zeros_like(full)
        marks = np.zeros_like(full)
        for i in np.flatnonzero(g['row']):
            t = i-1
            keep = seat[t]
            eligible = full[t]&np.isfinite(x[t])&(x[t]>0)
            seq = np.flatnonzero(eligible)
            seq = seq[np.argsort(-x[t,seq],kind='stable')]
            candidates = keep&up[t-1]&down[t]
            if key=='R':
                candidates = keep&(g['week'][t]!=g['week'][i])
            marks[i] = candidates
            if not g['row'][t] or (key=='J' and candidates.any()):
                seat[i,seq[:3]] = g['passed'][t,seq[:3]]
                continue
            seat[i] = keep
            weak = np.flatnonzero(candidates&eligible)
            new = seq[~keep[seq]&g['passed'][t,seq]]
            if len(weak) and len(new):
                out = weak[np.argmin(x[t,weak])]
                if x[t,new[0]]>x[t,out]:
                    seat[i,out] = False
                    seat[i,new[0]] = True
        f[key+'right'] = seat.repeat(9,axis=0)
        f[key+'mark'] = marks
    return f


def plan(g):
    return {k:g['k']&g.get(k+'right',g['right']) for k in 'ABCHPGQJR'}


def execute(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    if key in 'CJR':
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
        events[::9,0] = g[key+'mark']
        events[1:,1] = g['right'][1:]&~g['right'][:-1]
        events[1:,2] = ~g['right'][1:]&g['right'][:-1]
        return dict(x,events=events),x['held'].astype(float)
    lock = np.zeros(m,bool)
    extended = np.zeros(m,bool)
    age = np.zeros(m,int)
    start = np.full(m,-1,int)
    snapshots = np.zeros_like(target)
    def better(i,j,p):
        v = g['relative'][i]
        return (np.isfinite(v[j]) and np.isfinite(v[p]) and g['k'][i,p]
                and v[p]>v[j]*(1. if key=='G' else 1.001))
    class Chain(author70._Queue):
        old = new = -1
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            start[fills>0] = t
            age[fills!=0] = 0
            extended[fills!=0] = False
            snapshots[t] = self.held

        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            if key in 'AHP':
                return super().change_right(t,old,new,last,new_month,entry,exit_,k0)
            self.old = self.new = -1
            end = self.held&~old
            gone = np.flatnonzero(old&~new&g['k'][t-1]&self.held&(self.sell_at<0))
            incoming = np.flatnonzero(new&~old&g['k'][t-1]&~self.held)
            keep = np.zeros(m,bool)
            if len(gone) and len(incoming):
                j,p = gone[0],incoming[0]
                events[t,0,j] = True
                self.old,self.new = j,p
                keep[j] = not better(t-1,j,p)
                events[t,1,j] = keep[j]
            super().change_right(t,old|end,(new|keep)&~end,last,new_month,entry,exit_,k0)

        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            allow = right.copy()
            if key in 'AHP':
                lock[~g['k'][i]] = False
                st[lock&~self.held] = False
                for j in np.flatnonzero(valid&right&self.held&(start<=i)&(self.sell_at<0)):
                    age[j] += 1
                    if age[j]<9:
                        continue
                    up = g['c'][i,j]>g['o'][start[j],j]
                    if age[j]==9:
                        events[i,0,j] = True
                        if key!='P' and not up:
                            lock[j] = st[j]
                            st[j] = False
                            events[i,1,j] = True
                            continue
                    if key!='H' and (extended[j] or not state[j]):
                        extended[j] = True
                        st[j] = up
                        events[i,2,j] = up
                        if not up:
                            lock[j] = state[j]
            elif self.old>=0:
                j,p = self.old,self.new
                if self.held[j] or snapshots[i,j]:
                    st[p] = False
                if self.held[j] and self.sell_at[j]<0:
                    st[j] = allow[j] = g['k'][i,j]
                    if key!='Q' and st[j] and valid[j] and valid[p] and better(i,j,p):
                        events[i,2,j] = True
                        st[j] = False
            super().close(i,valid,st,allow,entry,exit_,orders)
    with patch.object(author70,'_Queue',Chain):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held'].astype(float)
