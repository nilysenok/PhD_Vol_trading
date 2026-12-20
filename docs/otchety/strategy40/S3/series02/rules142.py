"""Separate loss of a signal, capacity at a valid open, and rollover expiry."""
from unittest.mock import patch
import author70
import numpy as np


def features(g):
    c = g['c']
    v = np.full_like(c,-np.inf)
    for j in range(c.shape[1]):
        t = np.flatnonzero(np.isfinite(c[:,j]))
        v[t[9:],j] = c[t[9:],j]/c[t[:-9],j]
        v[:,j] = v[np.maximum.accumulate(np.where(np.isfinite(c[:,j]),np.arange(len(c)),0)),j]
    return dict(relative=v)


def plan(g):
    return dict.fromkeys('ABCHGJ',g['k']&g['right'])


def rank(g,t,j):
    names = np.where(g['right'][t])[0]
    return sorted(names,key=lambda p:-g['relative'][t,p]).index(j)


def execute(g,key,delays,target):
    n,m = target.shape
    lock = np.zeros(m,bool)
    roster = np.zeros(m,bool)
    floor = np.zeros(m,int)
    events = np.zeros((n,2,m),bool)
    class Restrict(author70._Queue):
        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            active = g['k'][t-1]
            if key in 'AH':
                lock[:] |= old & ~new & active
                if key=='H':
                    lock[:] |= new & ~old & active
                events[t,0] = (old^new)&active&(old|(key=='H'))
            if key in 'BG':
                lock[:] &= new
            if key in 'CJ':
                roster[:] = new & ~old
                lock[:] = (self.buy_at>=0)&new
                events[t,0] = lock
            super().change_right(t,old,new,last,new_month,entry,exit_,k0)

        def opening(self,t,p,right,fills):
            due = (self.buy_at==t)&right&np.isfinite(p)
            super().opening(t,p,right,fills)
            if key in 'BG':
                for j in np.flatnonzero(due&(fills==0)):
                    assert self.held.sum()==3
                    events[t,0,j] = True
                    lock[j] = True
                    floor[j] = rank(g,t-1-(t%9!=0),j)

        def close(self,i,valid,state,right,entry,exit_,orders):
            lock[~g['k'][i]] = False
            for j in np.flatnonzero(lock&valid&state&~self.held):
                if key=='B' and rank(g,i,j)<floor[j]:
                    lock[j] = False
                if key=='C' and not (roster&g['k'][i]).any():
                    lock[j] = False
                events[i,1,j] = lock[j]
            super().close(i,valid,state&(~lock|self.held),right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Restrict):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held'].astype(float)
