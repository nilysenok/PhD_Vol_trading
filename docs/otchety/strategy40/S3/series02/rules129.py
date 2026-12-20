"""One physical position, possible handoff or withdrawal before the promised sale."""
from unittest.mock import patch
import numpy as np
import author70
import s3hold


def features(g):
    support = np.zeros_like(g['k'])
    for j in range(len(support.T)):
        p = g['c'][:,j]
        t = np.flatnonzero(np.isfinite(p))
        support[t[18:],j] = p[t[18:]]>np.maximum(p[t[9:-9]],p[t[:-18]])
        support[:,j] = support[np.maximum.accumulate(np.where(np.isfinite(p),np.arange(len(p)),0)),j]
    return dict(support=support)


def plan(g):
    base = g['k']&g['right']
    both = (g['support']|base)&g['right']
    stamp = np.arange(len(base))[:,None]+1
    enter = base&np.isfinite(g['o'])
    a = np.maximum.accumulate(enter*stamp,axis=0)>np.maximum.accumulate(~both*stamp,axis=0)
    return dict(A=a,B=base,C=base,H=base,J=base)


def deferred(g,key,delays,target):
    removed = np.zeros_like(target)
    live = {}
    class Sale(author70._Queue):
        def close(self,i,valid,state,right,entry,exit_,orders):
            super().close(i,valid,state,right,entry,exit_,orders)
            for j in np.flatnonzero((orders<0)&right):
                self.sell_at[j] += 2
                live[j] = self.sell_at[j]
            if key=='B':
                for j,end in list(live.items()):
                    if valid[j] and state[j] and right[j] and i+1+int(i%9!=8)<=end:
                        self.sell_at[j] = -1
                        removed[i,j] = True
                        del live[j]

        def opening(self,i,p,right,fills):
            for j,end in list(live.items()):
                if i>=end:
                    del live[j]
            super().opening(i,p,right,fills)

        def change_right(self,i,old,new,last,new_month,entry,exit_,k0):
            if new_month:
                live.clear()
            super().change_right(i,old,new,last,new_month,entry,exit_,k0)
    with patch.object(author70,'_Queue',Sale):
        x = author70.execute(g['o'],target,g['right'],g['month'],*delays)
    return dict(x,removed=removed),x['held'].astype(float)


def execute(g,key,delays,target):
    if key in 'BH':
        return deferred(g,key,delays,target)
    args = (g['o'],target,g['right'],g['month'],*delays)
    if key=='A':
        with s3hold.queues(g)[0]:
            x = author70.execute(*args)
        return x,x['held'].astype(float)
    x = author70.execute(*args)
    w = x['held'].astype(float)*.5
    for j in range(w.shape[1]):
        first = np.where(x['fills'][:,j]>0)[0]
        end = np.r_[np.where(x['fills'][:,j]<0)[0],len(w)]
        for t,z in zip(first,end):
            u = t+1
            if key=='C':
                valid = np.isfinite(g['c'][t:t+3,j])&g['support'][t:t+3,j]
                if not valid.any():
                    continue
                i = t+np.where(valid)[0][0]
                u = i+delays[0]+int(i%9!=8)
            if u>=z or g['month'][t]!=g['month'][u] or not np.isfinite(g['o'][u,j]):
                continue
            p = u-1-int(u%9!=0)
            if not g['right'][u,j] or (x['orders'][t-1:p+1,j]<0).any():
                continue
            if g['k'][t-1:p+1,j].all():
                w[u:z,j] = 1
    return x,w
