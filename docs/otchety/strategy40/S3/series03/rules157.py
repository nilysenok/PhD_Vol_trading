from daily3 import frame,take,empty
import numpy as np


def schedule(d):
    r,m = empty(d,'ABCDEFH')
    leader = trial = mark = None
    floor = np.inf
    for i in np.flatnonzero(d['row']):
        p = frame(d,i)
        init = not d['row'][i-1]
        on = take(p)
        fall = d['k'][i-2]&~p.active
        up = d['fresh'][i-2]&d['fresh'][i-1]&~d['k'][i-2]&p.active
        ratio = p.passed[p.first].mean() if len(p.first) else np.nan
        for key in r:
            old = r[key][i-1]
            new = on
            if init:
                publish = True
            elif key=='H':
                publish = p.lead is not None and p.lead!=leader
            elif old.any():
                publish = (fall&old).any() or (key in 'ABCE' and not on.any())
                if key=='C' and trial is not None:
                    if publish:
                        new = np.zeros_like(on)
                        trial = None
                    elif p.lead is not None and p.lead!=trial:
                        trial = None
                        publish = True
            elif key=='A':
                publish = ratio>max(.5,floor)
            elif key=='B':
                publish = up.sum()>=2
            elif key=='C':
                publish = False
                if mark is not None:
                    j,x = mark
                    choices = p.first[on[p.first]&(p.first!=j)&(p.x[p.first]>=x)]
                    if len(choices):
                        trial = choices[0]
                        new = np.arange(len(on))==trial
                        publish = True
            else:
                publish = key in 'EF'
            m[key][i] = publish
            r[key][i] = new if publish else old
            if key=='A' and not r[key][i].any():
                if old.any():
                    floor = np.inf
                floor = min(floor,ratio)
            if key=='C' and not r[key][i].any():
                if old.any():
                    mark = None
                if mark is None and len(p.first):
                    prior = p.first[old[p.first]]
                    j = prior[0] if len(prior) else p.first[0]
                    mark = j,p.x[j]
        if p.lead is not None:
            leader = p.lead
    return r,m
