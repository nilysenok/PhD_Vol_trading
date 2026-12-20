from unittest.mock import patch
import numpy as np
import author70
from rules142 import features as pace
from rules146 import features as cover


def features(g):
    return dict(pace(g),**cover(g))


def plan(g):
    return {k:g['k']&g['right'] for k in 'ABCHGDJE'}


def execute(g,key,delays,target):
    q = dict(A=(batch,'B'),H=(batch,'G'),B=(remaining,'C'),G=(remaining,'J'),D=(remaining,'R'),
             C=(contest,'B'),J=(contest,'G'),E=(contest,'Q'))
    fn,k = q[key]
    return fn(g,k,delays,target)


def batch(g,key,delays,target):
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
                if self.first>=0 and self.first<i//9*9:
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


def remaining(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
    saved = np.zeros_like(target)
    cost = np.zeros((n,m))
    partial = np.zeros_like(target)
    class Rule(author70._Queue):
        old = new = due = -1
        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            end = self.held&~old
            self.old = self.new = self.due = -1
            keep = np.zeros(m,bool)
            gone = np.flatnonzero(self.held&old&~new&g['k'][t-1]&(self.sell_at<0))
            added = np.flatnonzero(~old&new&g['k'][t-1]&~self.held)
            rank = int(key in 'CJR')
            if key in 'BGQCJR' and len(gone)>rank and len(added):
                self.old,self.new = gone[rank],added[0]
                keep[self.old] = key!='Q'
                events[t,0,self.old] = True
                if rank:
                    self.due = t+exit_-1
            super().change_right(t,old|end,(new|keep)&~end,last,new_month,entry,exit_,k0)

        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            saved[t] = self.held
            if t:
                cost[t] = cost[t-1]
            cost[t,fills>0] = p[fills>0]
            if t:
                partial[t] = partial[t-1]&self.held
            j = self.old
            if j>=0 and 0<=self.due<=t and np.isfinite(p[j]):
                partial[t,j] = self.held[j]
                self.due = -1

        def close(self,i,valid,state,right,entry,exit_,orders):
            st = state.copy()
            allow = right.copy()
            if key in 'AH':
                st &= self.held|~g['local'][i]
            if key in 'AP':
                st &= ~g['daily'][i]
            j,p = self.old,self.new
            if j>=0:
                if key in 'BGQ':
                    release = not self.held[j] and not saved[i,j]
                    if not (release and (key=='G' or g['high'][i,p])):
                        st[p] = False
                if self.held[j] and key!='Q':
                    allow[j] = True
                    st[j] = g['k'][i,j]
                    if key in 'CJR' and valid[j] and self.sell_at[j]<0 and st[j]:
                        last = (i//9)*9-1
                        damage = (last>=0 and saved[last,p] and g['k'][last,p]
                                  and g['c'][last,p]<cost[last,p])
                        if (damage or key=='J') and (g['low'][i,j] or key=='R'):
                            events[i,2,j] = True
                            st[j] = False
            super().close(i,valid,st,allow,entry,exit_,orders)
            if p>=0 and orders[p]>0:
                events[i,1,p] = True
                if key in 'BGQ':
                    self.old = self.new = -1
    with patch.object(author70,'_Queue',Rule):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held']-partial*.5


def contest(g,key,delays,target):
    n,m = target.shape
    events = np.zeros((n,3,m),bool)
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
                    prior = i//9*9-1
                    seen = prior>=0 and np.isfinite(g['c'][prior,[j,p]]).all()
                    if key!='Q' and st[j] and valid[j] and seen and better(prior,j,p):
                        events[i,2,j] = True
                        st[j] = False
            super().close(i,valid,st,allow,entry,exit_,orders)
    with patch.object(author70,'_Queue',Chain):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held'].astype(float)


