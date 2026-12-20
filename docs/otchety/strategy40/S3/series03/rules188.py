import numpy as np
from daily3 import take

LIVE = 'BCF'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if key in 'AD':
        lead = s.pop('pending',None)
        if p.meeting:
            s['pending'] = p.lead
        if lead is not None:
            ok = key=='D' or p.lead==lead
            trace[lead] = 1 if ok else 2
            if ok:
                return p.prev
        return None
    if key=='E':
        return p.base if p.meeting else None
    if key=='B':
        sell = s.setdefault('sale',np.zeros(17,bool))
        buy = s.setdefault('purchase',np.zeros(17,bool))
        sell &= ~(fills[-9:]<0).any(0)
        buy &= ~(fills[-9:]>0).any(0)&d['hour_k'][i-1].all(0)
        if p.meeting:
            out = p.base.copy()
            if (sell|buy).any():
                out &= old
                trace[sell] = 3
                trace[buy] = 4
            sell |= old&h&~out
            buy &= out
            buy |= out&~old&~h&p.active
            return out
    elif p.meeting:
        s.clear()
        out = p.base.copy()
        for j,y in zip(np.flatnonzero(old&h&~out),np.flatnonzero(out&~old&~h)):
            out[y] = False
            s[y] = j,False
            trace[y] = 5
        return out
    elif s:
        out = old.copy()
        for y,(j,ready) in list(s.items()):
            sold = (fills[-9:,j]<0).any()
            equal = d['fresh'][i-2:i,[j,y]].all()
            higher = False
            if equal:
                a,b = (d['c'][i-1,[j,y]]/d['c'][i-2,[j,y]]).round(12)
                higher = b>a
            if (key=='F' and sold) or (key=='C' and ready and higher):
                out[y] = True
                trace[y] = 6
                del s[y]
            elif sold:
                s[y] = j,True
        if not np.array_equal(old,out):
            return out
