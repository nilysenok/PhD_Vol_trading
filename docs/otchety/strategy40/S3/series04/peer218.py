import math
import numpy as np
from daily3 import pick
from daily3 import view
from peer190 import review as review190
LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key=='D':
        return review190(d,p,key,s,old,held,fills,why)
    queue=s.setdefault('queue',{})
    for j in list(queue):
        point,origin,record=queue[j]
        if point<i-1:
            for x in d['hour_c'][i-2,:,j]:
                if math.isfinite(x):
                    queue[j][2]=max(queue[j][2],round(x,12))
        if key=='F':
            continue
        for u in range(9):
            if not d['hour_k'][i-1,u,j] or (key=='B' and round(d['hour_c'][i-1,u,j],12)<origin):
                del queue[j]
                why[j]=2
                break
    missing=(old-p.prev)-actual
    if not (p.meeting or missing):
        return None
    team=actual&old
    sold=[j for j in missing if -1 in fills[-9:,j]]
    for j in sold:
        why[j]=5
    if sold and key!='E':
        def order(j):
            return ((-1 if key=='C' else 1)*queue[j][0],j)
        for j in sorted(queue,key=order):
            if j not in p.passed or j not in p.first or j in team or not d['hour_k'][i-1,-1,j]:
                continue
            if key=='C' and round(d['c'][i-1,j],12)<=queue[j][2]:
                continue
            team.add(j)
            why[j]=7 if j in p.base else 8
            break
    for j in p.first+sorted(p.base-set(p.first)):
        if j in p.base and len(team)<3:
            team.add(j)
    for j in team:
        queue.pop(j,None)
    if not (team&actual)-p.base:
        queue.clear()
    elif p.meeting and key!='E':
        for j in p.base-team-set(queue):
            if d['hour_k'][i-1,-1,j] and d['fresh'][i-1,j]:
                z=round(d['c'][i-1,j],12)
                queue[j]=[i,z,z]
                why[j]=1
    return team
