import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    def diff(a,b):
        if a not in p.first or b not in p.first:
            return 0
        return round(p.x[a]*1e12)-round(p.x[b]*1e12)
    if p.meeting:
        s.clear()
        new = p.base-old
        gone = old-p.base
        former = [j for j in p.first if j in gone]+sorted(gone-set(p.first))
        team = set(p.base)
        for m,j in enumerate([v for v in p.first if v in new]+sorted(new-set(p.first))):
            rivals = {v:diff(j,v) for v in gone if diff(j,v)>0}
            rival = former[m] if m<len(former) else None
            if key in 'BEI':
                if not rivals:
                    continue
                s[j] = rivals
            elif key in 'ADG':
                if rival not in rivals:
                    continue
                s[j] = {rival:rivals[rival]}
            else:
                if rival not in actual:
                    continue
                team.discard(j)
                s[j] = gone&actual if key=='J' else {rival}
            why[j] = 1
        return team
    team = set(old)
    for j in list(s):
        group = s[j]
        if key in 'CFJ':
            if key!='F' and not any(-1 in fills[-9:,v] for v in group):
                continue
            del s[j]
            team.add(j)
        elif j in actual or 1 in fills[-9:,j]:
            del s[j]
        elif key in 'DAG':
            k, = group
            remove = j not in p.first[:3] if key=='D' else diff(k,j)>0
            if key=='A':
                remove &= diff(k,j)>=group[k]
            if remove:
                team.remove(j)
                del s[j]
        elif key=='E' and j in p.first[:3] or key=='B' and any(diff(j,k)>0 for k in group) or (
                key=='I' and all(diff(j,k)>0 for k in group)):
            team.add(j)
        else:
            team.discard(j)
        if (j in team)!=(j in old):
            why[j] = 2 if j in team else 3
    if team!=old:
        return team
