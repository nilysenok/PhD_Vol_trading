import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    if p.init:
        return p.base
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if key in 'DE':
        if p.meeting:
            return p.base
        return
    opened = s.setdefault('open',{})
    loss = s.setdefault('negative',{})
    ban = s.setdefault('skip',{})
    for j in list(ban):
        active = ban[j]
        for v in [d['hour_k'][i-2,8,j],*d['hour_k'][i-1,:,j]]:
            if active and not v:
                del ban[j]
                break
            if v and j in p.prev:
                active = ban[j] = True
    prices = d['hour_o'][i-1].round(12)
    basis = dict(loss)
    for j in range(17):
        for hour in range(9):
            trade = fills[hour-9,j]
            price = prices[hour,j]
            if trade<0:
                row = opened.pop(j)
                points = row['turns']+[(price,0)]
                gain,prev = 0.,0.
                for (p0,w),(p1,_) in zip(points,points[1:]):
                    gain += w*math.log(p1/p0)-.0005*abs(w-prev)
                    prev = w
                gain -= .0005*prev
                if price<points[0][0]:
                    loss[j] = max(-np.round(gain,10),0.)
                    if key=='F':
                        ban[j] = False
                else:
                    loss.pop(j,None)
            elif trade>0:
                w = .5 if j in basis else 1.
                mates = set(np.flatnonzero(held[hour-9]))-{j}
                opened[j] = dict(turns=[(price,w)],need=basis.get(j),high=price,at=None,mates=mates)
            elif j in opened and opened[j]['at']==(i-1,hour) and math.isfinite(price):
                opened[j]['turns'].append((price,1.))
    if key=='F':
        why[list(ban)] = 4
        allowed = p.base-set(ban)
        if p.meeting or allowed!=old:
            return allowed
        return
    why[list(loss)] = 3
    for j,row in opened.items():
        if row['need'] is None or row['at'] is not None:
            continue
        fresh = d['fresh'][i-1,j]
        close = np.round(d['c'][i-1,j],12)
        if key=='A':
            ok = fresh and close>row['high']
            if fresh:
                row['high'] = max(close,row['high'])
        elif key=='B':
            a = next((h for h in range(8,-1,-1) if fills[h-9,j]>0),-1)
            ok = any(-1 in fills[9*(i-1)+a+1:,q] for q in row['mates'])
        else:
            opening = row['turns'][0][0]
            ok = fresh and np.round(math.log(close/opening)/2-.00025,10)>=row['need']
        if ok and j in p.base&old and d['hour_k'][i-1,8,j]:
            why[j] = 2
            row['at'] = i,d['lag'][0]-1
    if p.meeting:
        return p.base


def size(g,x,key,lag):
    from peerSize4 import portions
    def recent(t,j):
        if key in 'DEF':
            return key=='E'
        stop = t//9*9
        exits = np.flatnonzero(x['fills'][:stop,j]<0)
        if not len(exits):
            return False
        z = exits[-1]
        a = np.flatnonzero(x['fills'][:z,j]>0)[-1]
        return np.round(g['o'][z,j],12)<np.round(g['o'][a,j],12)
    return portions(g,x,key,lag,recent)
