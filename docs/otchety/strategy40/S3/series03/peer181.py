import math
import numpy as np
from daily3 import pick

LIVE = 'ABCEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    t = p.day-1
    actual = set(np.flatnonzero(held[-1]))
    if key in ('A','D'):
        ready = s.get('pending',False)
        s['pending'] = p.meeting
        if ready:
            out = p.prev.copy()
            if key=='A':
                for j in sorted((old-out)&pick(p)&actual):
                    if any(fills[-9:,j]) or not all(d['hour_k'][t,:,j]):
                        continue
                    if len(out)==3:
                        newcomers = sorted(out-old)
                        if not newcomers:
                            break
                        score = lambda y:p.first.index(y) if y in p.first else 17+y
                        out.remove(max(newcomers,key=score))
                    why[j] = 1
                    out.add(j)
                    break
            return out
        return
    if key=='B' or key=='E':
        if p.meeting:
            s['list'] = p.base-old
            return p.base&old
        if actual<=p.base:
            names = [j for j in p.first[:3] if j in s.get('list',set())&p.passed]
            if names:
                s.clear()
                selected = names if key=='E' else names[:1]
                for j in selected:
                    why[j] = 2
                return set(selected)|old
        return
    if p.meeting:
        s.clear()
        leaving = actual&(old-p.base)
        entering = (p.base-old-actual)&p.active
        if leaving and entering:
            s['watch'] = min(leaving),min(entering)
        return p.base
    if not s:
        return
    before,after = s['watch']
    for u in range(9):
        if fills[-9+u,before]==-1:
            s.setdefault('exit',d['hour_o'][t,u,before])
        if fills[-9+u,after]==1:
            s['entry'] = d['hour_o'][t,u,after]
        if fills[-9+u,after]==-1:
            s.clear()
            return
    if not ('exit' in s and 'entry' in s and before in p.passed&p.active):
        return
    if all(d['fresh'][t,j] for j in (before,after)):
        ratio = (d['c'][t,after]*s['exit'])/(d['c'][t,before]*s['entry'])
        down = round(math.log(ratio)-.001,10)<0
        why[before] = 3 if down else 4
        s.clear()
        if key=='F' or down:
            return (old-{after})|{before}
