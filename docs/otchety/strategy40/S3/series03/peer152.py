from daily3 import view,pick,empty,assign
import numpy as np


def schedule(d):
    rights,moves = empty(d,'ABCHDE')
    x,y,both = [],[],[]
    last = []
    waiting = None
    for i in np.where(d['row'])[0]:
        f = view(d,i)
        p,q = (f.price[0],f.pace[0]) if f.price else (None,None)
        first = not x
        meet = f.lead is not None
        new = meet and both[-1:]!=[p]
        a = new and bool(both) and y[-1]==both[-1]
        b = p!=q and x[-1:]==[q] and y[-1:]==[p] and p in both
        c = meet and len(x)>1 and None not in x[-2:] and all(
            len(set(r[-2:]))==2 and r[-1]!=p for r in (x,y))
        d1 = p is not None and last[-1:]!=[p]
        target = pick(f)
        for k,event in zip('ABCHDE',(a,b,c,new,d1,waiting is not None)):
            assign(i,rights,moves,k,waiting if k=='E' and not first else target,first or event)
        waiting = target if d1 and not first else None
        x.append(p)
        y.append(q)
        if p is not None:
            last.append(p)
        if meet:
            both.append(p)
    return rights,moves
