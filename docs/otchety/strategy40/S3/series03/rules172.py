import numpy as np
from roles3 import drive
from daily3 import take
from night3 import bars


def collect(d):
    marks = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','banC','break')}
    def step(p,s):
        i = p.day
        breaks = np.diff(d['ordinal'][i-6:i])>=3
        last = breaks[-1]
        if last:
            s['A'] = None
            marks['break'][i,0] = 1
        output = {}
        if p.init:
            output = dict.fromkeys('ABCDEF',p.target)
        if not last:
            start = i-5+np.flatnonzero(breaks)[-1] if breaks.any() else i-6
            valid = p.valid&d['fresh'][start:i].all(0)
            seq = p.first[valid[p.first]]
            if len(seq):
                ids = np.sort(seq)
                rel = p.close[ids]/d['c'][start,ids]
                j = ids[(rel/np.median(rel)).round(12).argmax()]
                if j==seq[0] and s.get('A')!=j:
                    output['A'] = p.target
                    s['A'] = j
                    if not p.init:
                        marks['A'][i,j] = 1
            if p.lead is not None and p.lead!=s.get('D'):
                s['D'] = p.lead
                output['D'] = p.target
        if not p.meeting or p.init:
            return output
        g,u = bars(d,i,i-5)
        prev = d['hh'][i-2].round(12)
        hits = np.flatnonzero((p.x==1)&(prev<1)&(prev>0)&d['fresh'][i-2]&p.valid&
                              (g[-1].round(12)>0))
        keep = np.ones_like(p.valid)
        keep[hits[1:]] = False
        output['E'] = take(p,keep)
        output['B'] = output['E'] if last else p.target
        if last:
            marks['B'][i,hits[1:]] = 1
        for key in 'CF':
            old = p.previous[key]
            new = p.target.copy()
            for a,j in zip(np.flatnonzero(old&~p.target),np.flatnonzero(p.target&~old)):
                pair = [a,j]
                valid = breaks&d['k'][i-6:i-1,pair].all(1)
                if not valid.any() or not np.isfinite(g[:,pair]).all():
                    continue
                total = (g[:,pair]+u[:,pair]).sum(0)
                if key=='C':
                    total -= g[:,pair][valid].sum(0)
                    marks['C'][i,j] = valid.sum()
                if np.round(total[1],12)<=np.round(total[0],12):
                    new[a],new[j] = True,False
                    if key=='C':
                        marks['banC'][i,j] = 1
            output[key] = new
        return output
    r,m = drive(d,'ABCDEF',step)
    return r,m,marks


def schedule(d):
    return collect(d)[:2]
