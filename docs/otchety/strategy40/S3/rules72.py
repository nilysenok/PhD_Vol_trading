"""Event-clock trend rules and their deterministic calendar controls."""
import numpy as np


def signals(o,h,l,c,end):
    ix = np.flatnonzero(np.isfinite(c))
    p = np.log(c[ix])
    changes = np.diff(p)
    ans = {}

    def add(name,idx,up,down):
        ans[name] = ix[np.asarray(idx,int)], np.asarray(up,bool), np.asarray(down,bool)

    ends = np.arange(8,len(p),9)
    distance = np.r_[0,np.cumsum(abs(changes))]
    selected, prev = [], 0
    for t in ends:
        if distance[t]-distance[prev]>=.04:
            selected.append(t)
            prev = t
    for name,e in (('A',np.array(selected,int)),('A2',ends)):
        blocks = p[e[:,None]-np.arange(9)]
        top = np.array([b.max() for b in (blocks[i-3:i] for i in range(3,len(e)))])
        bottom = np.array([b.min() for b in (blocks[i-3:i] for i in range(3,len(e)))])
        add(name,e[3:],p[e[3:]]>top,p[e[3:]]<bottom)
    anchor = 45
    events = []
    while anchor<len(p):
        width = 3*np.sqrt(np.mean(changes[anchor-45:anchor]**2))
        t = anchor+1
        if width>0:
            while t<len(p) and abs(p[t]-p[anchor])<=width:
                t += 1
            if t<len(p):
                events.append(t)
        anchor = t
    for name,e in (('B',np.array(events,int)),('B2',np.arange(54,len(p),9))):
        d = np.diff(p[e])
        add(name,e[1:],d>0,d<0)
    extreme = p[0]
    rising = False
    lows,highs,when,buy,sell = [],[],[],[],[]
    for t,x in enumerate(p):
        extreme = max(extreme,x) if rising else min(extreme,x)
        if abs(x-extreme)<.02:
            continue
        when.append(t)
        (highs if rising else lows).append(extreme)
        buy.append(not rising and len(highs)>=2 and highs[-1]>highs[-2] and lows[-1]>lows[-2])
        sell.append(rising and len(highs)>=2 and highs[-1]<highs[-2])
        rising = not rising
        extreme = x
    add('C',when,buy,sell)
    block = p[:9*len(ends)].reshape(-1,9)
    du,dv = np.diff(block.max(1)),np.diff(block.min(1))
    add('C2',ends[1:],(du>0)&(dv>0),du<0)
    return ans
