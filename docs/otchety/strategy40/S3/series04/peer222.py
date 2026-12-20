import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    mem = s.setdefault('trade',{})
    for bar,j in np.argwhere(fills[-9:]!=0):
        if fills[-9+bar,j]<0:
            mem.pop(j,None)
        else:
            paid = np.round(d['hour_o'][i-1,bar,j],12)
            mem[j] = dict(paid=paid,high=paid,state='full')
    if key!='E':
        for j in actual&old&p.base:
            if not d['hour_k'][i-1,8,j]:
                continue
            rec = mem[j]
            state = rec['state']
            has = d['fresh'][i-1,j]
            px = np.round(d['c'][i-1,j],12)
            top = rec['high']
            if has:
                rec['high'] = max(top,px)
            if state=='full' and has and px<rec['paid']:
                why[j] = 1
                rec.update(state='sale',decision=i)
            elif state in ('sale','half') and key!='D':
                if state=='sale':
                    off = d['lag'][1]-1
                    sale = d['hour_o'][i-1,off,j]
                    if not math.isfinite(sale):
                        rec['state'] = 'end'
                        continue
                    peers = set(np.flatnonzero(held[off-10]))-{j}
                    rec.update(level=np.round(sale,12),peers=peers,state='half')
                else:
                    off = 0
                ok = dict(A=has and px>=rec['level'],B=has and px>top,
                          C=any(-1 in fills[off-9:,q] for q in rec['peers']),F=True)
                if ok[key]:
                    rec['state'] = 'end'
                    why[j] = 2
    if p.meeting:
        return p.base


def size(g,x,key,lag):
    from peerSize4 import portions
    return portions(g,x,key,lag,lambda t,j:False)
