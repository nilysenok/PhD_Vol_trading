import numpy as np
from daily3 import take

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    i = p.day
    if p.init:
        return p.base
    h = held[-1].astype(bool)
    if p.meeting:
        s.clear()
        return p.base
    if key=='F' or old.sum()!=3 or s.get('done'):
        return
    if 'first' in s:
        j,t = s['first'],s['at']
        if key=='A' and p.lead is not None:
            trace[j] = 6
            s['done'] = True
            return
        if key!='E':
            movements = fills[9*t:,j]
            starts = np.flatnonzero(movements>0)
            if not len(starts):
                return
            a = starts[0]
            if a>=len(movements)-9:
                trace[j] = 3
            if key!='I':
                ends = np.flatnonzero((movements<0)&(np.arange(len(movements))>a))
                if not len(ends):
                    return
                b = ends[0]
                if b>=len(movements)-9:
                    trace[j] = 4
                if key in 'AG':
                    v = old.copy()
                    v[j],v[s['lost']] = False,True
                    trace[s['lost']] = 5
                    s['done'] = True
                    return v
                if key=='C':
                    z = d['hour_o'][t:i,:,j].ravel()
                    if np.log(z[b]/z[a])<=.001:
                        trace[j] = 8
                        s['done'] = True
                        return
    outside = take(p)&p.active&~p.base&~old&~h
    inside = old&p.base
    inside[p.first[:3]] = False
    options = p.first[outside[p.first]]
    remove = p.first[inside[p.first]]
    if not len(options) or not len(remove):
        return
    a,b = options[0],remove[-1]
    if p.x[a]<=p.x[b]:
        return
    if 'first' in s and key in 'CJ':
        t = s['at']-1
        if not d['fresh'][t,a] or d['c'][i-1,a]<=d['c'][t,a]:
            trace[a] = 9
            return
    v = old.copy()
    v[a],v[b] = True,False
    trace[b] = 2
    if 'first' in s:
        trace[a] = 7
        s['done'] = True
    else:
        s.update(first=a,lost=b,at=i,done=key=='D')
        trace[a] = 1
    return v
