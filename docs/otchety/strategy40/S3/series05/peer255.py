import math
import numpy as np
from daily3 import pick
from daily3 import view

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        s.clear()
        for j in p.base-old-actual:
            why[j] = 1
            s[j] = (i,None)
        return p.base
    if key=='E' or not s:
        return
    team = set(old)
    for j,(t,levels) in list(s.items()):
        if any(v==1 for v in fills[9*t:,j]):
            why[j] = 2
            del s[j]
            continue
        if key=='B' and not d['fresh'][t,j]:
            why[j] = 5
            del s[j]
            continue
        if j not in p.first:
            continue
        if levels is None:
            if p.first.index(j)<3:
                continue
            if key in ('I','B'):
                day = t-int(key=='I')
                if not d['c'][i-1,j]<d['c'][day,j]:
                    continue
            if key=='F':
                s[j] = t,()
                why[j] = 4
                continue
            if key in ('A','G','J','C'):
                before = view(d,i-1)
                rivals = [p.x[k] for k in p.first if k in before.first and j in before.first
                          and p.x[k]>p.x[j] and before.x[k]<before.x[j]]
                if len(rivals)>=2:
                    if key in ('J','C'):
                        s[j] = t,rivals[:2]
                        why[j] = 4
                        continue
                    left = i-2 if key=='G' else t-1
                    values = np.round(d['hh'][left:i,j],12)
                    if (all(d['fresh'][left:i,j]) and all(math.isfinite(x) and x>0 for x in values)
                            and all(x<y for x,y in zip(values,values[1:]))):
                        why[j] = 4
                        continue
        elif key=='C' and not any(p.x[j]>z for z in levels):
            continue
        elif key=='J' and not all(p.x[j]>z for z in levels):
            continue
        team.remove(j)
        why[j] = 3
        del s[j]
    if team!=old:
        return team
