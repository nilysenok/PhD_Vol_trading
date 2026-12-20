from unittest.mock import patch
import rules137 as previous_rule
"""Separate loss of a signal, capacity at a valid open, and rollover expiry."""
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


def rank(g,t,j):
    names = np.where(g['right'][t])[0]
    t = max(0,t//9*9-1)
    return sorted(names,key=lambda p:-g['relative'][t,p]).index(j)


def other(g,key,delays,target):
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
                    floor[j] = rank(g,t,j)

        def close(self,i,valid,state,right,entry,exit_,orders):
            lock[~g['k'][i]] = False
            for j in np.flatnonzero(lock&valid&state&~self.held):
                if key=='B' and rank(g,i,j)<floor[j]:
                    lock[j] = False
                if key=='C' and not (roster&g['k'][max(0,i//9*9-1)]).any():
                    lock[j] = False
                events[i,1,j] = lock[j]
            super().close(i,valid,state&(~lock|self.held),right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Restrict):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,events=events),x['held'].astype(float)

def links(g,x,key):
    n,m = g['o'].shape
    blocked = np.zeros((n,m),bool)
    events = np.zeros((n,3),int)
    last = {}
    starts = np.r_[0,np.flatnonzero(np.diff(g['month']))+1,n]
    for s,u in zip(starts[1:],starts[2:]):
        old,new = g['right'][s-1],g['right'][s]
        pairs = {}
        for j,i in zip(np.flatnonzero(old&~new),np.flatnonzero(new&~old)):
            pairs[j,i] = s
            if (i,j) not in last:
                continue
            events[s,0] += 1
            prev = last[i,j]
            sold = np.flatnonzero(x['fills'][prev:s,i]<0)+prev
            bought = np.flatnonzero(x['fills'][prev:s,j]>0)+prev
            if not len(sold) or not len(bought) or sold[0]>=bought[0]:
                continue
            events[s,1] += 1
            end = np.flatnonzero(x['fills'][bought[0]:u,j]<0)+bought[0]
            if not len(end):
                continue
            net = np.round(previous_rule.income(g,j,bought[0],end[0],True),10)
            if net>=0:
                continue
            begin = max((end[0]//9+1)*9,s)
            if begin>=u:
                continue
            events[begin,2] += 1
            blocked[begin:u,i] = (key=='G')|(net+np.log(g['c'][begin:u,i]/g['o'][sold[0],i])<0)
        last = pairs
    return blocked,events



def plan(g):
    return {k:g['k']&g['right'] for k in 'ABCHGJ'}


def execute(g,key,delays,target):
    if key in 'AH':
        with patch.object(previous_rule,'links',links):
            return previous_rule.execute(g,dict(A='B',H='G')[key],delays,target)
    return other(g,key,delays,target)
