import numpy as np
import pandas as pd
import peer70


def plan(g):
    return {k:g['k']&g['right'] for k in 'GHCBA'}


def realized(g,j,b,s):
    op = g['o'][b:s+1,j]
    path = np.log1p(g['div'][b+1:s+1,j]/op[1:])
    return np.round(np.log(op[-1]/op[0])+np.nansum(path)-.001,10)


def links(g,x,key):
    months,inv = np.unique(g['month'],return_inverse=True)
    t = np.where(np.r_[True,np.diff(inv)!=0])[0]
    points = g['right'][t[1:]].astype(int)-g['right'][t[1:]-1].astype(int)
    maps = []
    for z in points:
        maps.append(dict(zip(np.where(z>0)[0],np.where(z<0)[0])))
    wait = np.zeros_like(g['k'])
    notes = np.zeros((len(wait),3),int)
    for k in range(1,len(maps)):
        begin,mid = t[k:k+2]
        stop = t[k+2] if k+2<len(t) else len(wait)
        for i,j in maps[k].items():
            if maps[k-1].get(j)!=i:
                continue
            notes[mid,0] += 1
            a = x['fills'][begin:mid,i]
            b = x['fills'][begin:mid,j]
            if -1 not in a or 1 not in b or a.argmin()>=b.argmax():
                continue
            notes[mid,1] += 1
            price = g['o'][begin+a.argmin(),i]
            start = begin+b.argmax()
            after = x['fills'][start:stop,j]
            if -1 in after:
                end = start+after.argmin()
                value = realized(g,j,start,end)
                if value<0:
                    notes[max(mid,end),2] += 1
                    for time in range(max(mid,end),stop):
                        wait[time,i] = key=='G' or np.log(g['c'][time,i]/price)<-value
    return wait,notes


def execute(g,key,delays,target):
    n,m = target.shape
    args = g['o'],target.copy(),g['right'],g['month'],*delays,False
    events = np.zeros((n,3),int)
    if key in 'BG':
        wait,events = links(g,peer70.execute(*args),key)
    edge = np.zeros_like(target)
    if key=='C':
        for j in range(m):
            high = pd.Series(g['h'][:,j]).dropna()
            cap = high.rolling(45).max().shift()
            edge[high.index,j] = g['c'][high.index,j]>cap.to_numpy()
    start = np.zeros(m,int)
    admitted = np.zeros(m,bool)
    class Filter(peer70.PositionQueue):
        def rollover(self,t):
            super().rollover(t)
            start[~self.right[t]] = t
            admitted[~self.right[t]] = False
            self.month_begin = t
        def observe_close(self,t,overnight):
            st = self.state[t].copy()
            admitted[~st] = False
            for j in np.where(st & ~self.position & np.isfinite(self.open[t]))[0]:
                tape = self.fills[start[j]:t+2,j]
                entries = start[j]+np.where(tape==1)[0]
                exits = start[j]+np.where(tape==-1)[0]
                if key in 'BG':
                    if wait[t,j] and not (self.fills[self.month_begin:t+2,j]>0).any():
                        self.state[t,j] = False
                elif key=='H':
                    self.state[t,j] = len(entries)==0
                elif key=='A' and len(entries)>=2:
                    losses = sum(realized(g,j,a,b)<0 for a,b in zip(entries,exits[exits>entries[0]]) if a<b)
                    if losses>=2:
                        admitted[j] |= g['c'][t,j]>max(self.open[entries,j])
                        self.state[t,j] = admitted[j]
                elif key=='C' and len(entries)>=2:
                    admitted[j] |= edge[t,j]
                    self.state[t,j] = admitted[j]
            super().observe_close(t,overnight)
            self.state[t] = st
    x = Filter(*args).run()
    return dict(x,events=events),x['held'].astype(float)
