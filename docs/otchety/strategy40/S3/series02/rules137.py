"""History of losses is reset with each continuous right, not each month."""
import numpy as np
from unittest.mock import patch
import author70
from rules135 import income


def plan(g):
    return dict.fromkeys('ABCHG',g['k']&g['right'])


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
            net = np.round(income(g,j,bought[0],end[0],True),10)
            if net>=0:
                continue
            begin = max(end[0],s)
            events[begin,2] += 1
            blocked[begin:u,i] = (key=='G')|(net+np.log(g['c'][begin:u,i]/g['o'][sold[0],i])<0)
        last = pairs
    return blocked,events


def execute(g,key,delays,target):
    n,m = target.shape
    args = g['o'],target,g['right'],g['month'],*delays
    events = np.zeros((n,3),int)
    if key in 'BG':
        blocked,events = links(g,author70.execute(*args),key)
    start = np.full(m,-1,int)
    level,done,bad = (np.zeros(m) for _ in range(3))
    approved = np.zeros(m,bool)
    returned = np.zeros(m,bool)
    class Gate(author70._Queue):
        def opening(self,t,p,right,fills):
            super().opening(t,p,right,fills)
            for j in np.flatnonzero(fills<0):
                if start[j]>=0 and right[j]:
                    bad[j] += np.round(income(g,j,start[j],t,True),10)<0
                    done[j] += 1
                start[j] = -1
                approved[j] = False
            for j in np.flatnonzero(fills>0):
                start[j] = t
                level[j] = max(level[j],p[j])
                returned[j] = True
        def change_right(self,t,old,new,last,new_month,entry,exit_,k0):
            if new_month:
                returned.fill(False)
            for a in (level,done,bad,approved):
                a[~new] = 0
            start[~new] = -1
            super().change_right(t,old,new,last,new_month,entry,exit_,k0)
        def close(self,i,valid,state,right,entry,exit_,orders):
            approved[~state] = False
            st = state.copy()
            for j in np.flatnonzero(state&~self.held&valid):
                if key in 'BG':
                    st[j] = returned[j] or not blocked[i,j]
                elif key=='H':
                    st[j] = done[j]==0
                elif key=='A' and bad[j]>=2:
                    approved[j] |= g['c'][i,j]>level[j]
                    st[j] = approved[j]
                elif key=='C' and done[j]>=2:
                    p = g['h'][:i,j]
                    t = np.flatnonzero(np.isfinite(p))
                    approved[j] |= len(t)>=45 and g['c'][i,j]>p[t[-45:]].max()
                    st[j] = approved[j]
            super().close(i,valid,st,right,entry,exit_,orders)
    with patch.object(author70,'_Queue',Gate):
        x = author70.execute(*args)
    return dict(x,events=events),x['held'].astype(float)
