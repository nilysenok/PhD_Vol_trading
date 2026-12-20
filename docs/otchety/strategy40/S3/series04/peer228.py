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
    price,second = key in 'ADG',key in 'BEI'
    track = s.setdefault('entries',{})
    denied,current = set(),set()
    def direction(j):
        if d['fresh'][i-1,j] and d['fresh'][i-2,j]:
            return np.sign(np.round(d['c'][i-1,j],12)-np.round(d['c'][i-2,j],12))
        return 0
    for j,(start,b,peers,last) in list(track.items()):
        if last is None:
            if j in sold:
                if key in 'DEF':
                    track.pop(j)
                    continue
                last = i-1
                track[j] = (start,b,peers,last)
            elif j in p.base:
                track.pop(j)
                continue
            elif j in alive:
                stop = direction(j)<0 if price else (
                    peers[1] in rise and peers[0] not in rise) if second else False
                if not stop:
                    current.add(j)
                why[j] = 6 if stop else 2
                continue
            else:
                continue
        elif j in p.prev-p.base:
            del track[j]
            continue
        if price:
            past = [np.round(d['c'][u,j],12) for u in range(last,i-1) if d['fresh'][u,j]]
            allow = d['fresh'][i-1,j] and past and np.round(d['c'][i-1,j],12)>max(past) and direction(b)<0
        elif second:
            allow = i-1>last and j in rise and not rise.intersection(peers)
        else:
            purchase = next((t for t in range(start*9,len(fills)) if fills[t,b]>0),None)
            allow = purchase is not None and -1 in fills[purchase+1:,b]
        if allow:
            why[j] = 5
            del track[j]
        else:
            why[j] = 4
            denied.add(j)
    new = [j for j in sequence if j in p.base-p.prev]
    if new:
        for j in (p.prev&alive)-p.base:
            peers = [q for q in p.first+sorted(alive-set(p.first)) if q in alive-{j}]
            if not price and len(peers)<2:
                continue
            if key in 'CFJ' and (len(new)>1 or not set(peers)<=p.base):
                continue
            track[j] = (i,new[0],peers,None)
            if key not in 'GIJ' and (not price or direction(j)>0):
                current.add(j)
                why[j] = 3
            else:
                why[j] = 1
    current |= alive&p.base
    for j in sequence:
        if len(current)<3 and j in p.base and j not in denied:
            current.add(j)
    if p.meeting or current!=old:
        return current
