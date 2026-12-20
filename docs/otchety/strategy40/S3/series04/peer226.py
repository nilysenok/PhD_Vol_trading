import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEFGIJ'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    on = set(np.flatnonzero(d['hour_k'][i-1,8]))
    rise,drop = set(),set()
    for j in range(17):
        path = [bool(d['hour_k'][i-2,8,j]),*d['hour_k'][i-1,:,j]]
        if j in on and not all(path):
            rise.add(j)
        if any(u and not v for u,v in zip(path,path[1:])):
            drop.add(j)
    sold = {j for j in range(17) if -1 in fills[-9:,j]}
    alive = actual&old&on
    sequence = p.first+sorted(p.base-set(p.first))
    a,b = key in 'ADG',key in 'BEI'
    track = s.setdefault('live',{})
    denied,current = set(),set()
    for j,(friends,waiting) in list(track.items()):
        if not waiting and j in sold:
            if key in 'DEF' or (a and sold!={j}):
                del track[j]
                continue
            track[j] = (friends,True)
            waiting = True
        if waiting:
            release = (j in rise-sold if a else bool(friends&drop) if b else len(friends&rise)==1)
            if release:
                track.pop(j)
                why[j] = 5
            else:
                denied.add(j)
                why[j] = 4
            continue
        if j in p.base:
            del track[j]
            continue
        if j not in alive:
            continue
        if a:
            end = False
        elif b:
            end = bool(friends&rise) and j not in rise
        else:
            falling = all(d['fresh'][i-1,q] and d['fresh'][i-2,q] and
                          np.round(d['c'][i-1,q],12)<np.round(d['c'][i-2,q],12) for q in friends)
            end = not friends<=actual or bool(friends&sold) or falling
        if end:
            why[j] = 6
        else:
            current.add(j)
            why[j] = 2
    for j in (alive&p.prev)-p.base:
        friends = set()
        ok = key in 'ABCDEF'
        if a:
            t = max(t for t in range(len(fills)) if fills[t,j]==1)
            purchase = np.round(d['hour_o'][t//9,t%9,j],12)
            ok &= bool(d['fresh'][i-1,j] and np.round(d['c'][i-1,j],12)>purchase)
        elif b:
            y = next((q for q in sequence if q in p.base-p.prev),None)
            if y is None:
                continue
            friends.add(y)
        else:
            friends = alive-{j}
            if len(friends)<2:
                continue
        track[j] = (friends,False)
        why[j] = 3 if ok else 1
        if ok:
            current.add(j)
    current |= alive&p.base
    for j in sequence:
        if len(current)<3 and j in p.base and j not in denied:
            current.add(j)
    if p.meeting or current!=old:
        return current
