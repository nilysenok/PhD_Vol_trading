import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        if key=='D':
            return pick(p,p.passed)
        s.clear()
        winners = set(p.base)
        reserve = iter([x for x in p.first[3:] if x not in p.passed])
        out = old-set(p.first[:3])
        seats = iter(sorted(out,key=lambda j:(p.first.index(j) if j in p.first else 17,j)))
        for j in p.first[:3]:
            if j in p.passed:
                continue
            why[j] = 1
            link = next(seats,None) if key in 'AG' else None
            alt = next(reserve,None) if key in 'CJ' or key=='F' else None
            if link is not None:
                winners.add(link)
            if key!='G':
                s[j] = link,alt
        return winners
    keep = set(old)
    moved = False
    for who in list(s):
        before,backup = s[who]
        in_race = who in (p.first if key=='I' else p.first[:3])
        if not in_race and key!='I':
            why[who] = 4
        else:
            first = None
            if key=='E':
                first = next((v for v in p.first[:3] if v in p.passed-keep),None)
            elif key!='F' and in_race and who in p.passed:
                first = who
            elif backup in p.passed and backup in p.first:
                if key=='J' or (not d['passed'][i-2,backup] and d['fresh'][i-2,backup]):
                    first = backup
            if first is None:
                continue
            keep.add(first)
            why[who] = 2 if who==first else 3
        moved = True
        keep.discard(before)
        s.pop(who)
    if moved:
        return keep
