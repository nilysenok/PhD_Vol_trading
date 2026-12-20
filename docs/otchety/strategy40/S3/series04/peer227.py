import math
import numpy as np
from daily3 import pick

LIVE = 'ABCDEF'


def review(d,p,key,s,old,held,fills,why):
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    previous = s.get('before_sale',[])
    s['before_sale'] = s.get('last',[])
    if p.init or p.meeting:
        s['last'] = [j for j in p.first if j in p.base]+sorted(p.base-set(p.first))
    order = s['last']
    top = set(order[:2])
    chosen = set(order)
    if key=='D' or (key=='A' and p.init):
        chosen = top
    elif not p.init:
        sells,bought = {},set()
        book = s.setdefault('entry',{})
        for pos,j in np.argwhere(fills[-9:]!=0):
            val = np.round(d['hour_o'][i-1,pos,j],12)
            if fills[pos-9,j]>0:
                book[j] = val
                bought.add(j)
            else:
                sells[j] = book.pop(j),val,pos
        live = {j for j in actual if d['hour_k'][i-1,8,j]}
        if key=='A':
            owner = s.get('witness')
            if owner is None:
                if len(sells)==1 and len(previous)>=2:
                    j = next(iter(sells))
                    a,b,t = sells[j]
                    prior = set(previous[:2])
                    if j in prior and a<b:
                        k = next(iter(prior-{j}))
                        if k in top&live and held[t-10,k]:
                            why[j] = 1
                            owner = k
            elif owner not in top or owner in sells:
                why[owner] = 4
                owner = None
            s['witness'] = owner
            if owner is None:
                chosen = top
            else:
                why[owner] = 2
        elif key=='B':
            forced = s.setdefault('forced',set())
            target = s.get('target')
            if target is not None:
                k,v = target
                if d['fresh'][i-1,k] and np.round(d['c'][i-1,k],12)>v:
                    target = None
                    why[k] = 5
            bad = sorted(k for k in forced if k in sells and sells[k][0]>sells[k][1])
            if bad:
                target = bad[0],sells[bad[0]][1]
            s['target'] = target
            if target:
                chosen = top
                why[target[0]] = 2
            forced.difference_update(sells)
            new = (old-chosen)&live
            why[list(new)] = 3
            forced.update(new)
        elif key in 'CF':
            if len(sells)>1 or (key=='F' and sells):
                s['step'] = True
                why[list(sells)] = 1
            elif len(bought)==1 and s.get('step'):
                why[list(bought)] = 5
                s['step'] = False
            if s.get('step'):
                rest = [j for j in order if j not in live]
                chosen.difference_update(rest[1:])
                why[rest[1:]] = 4
    if p.meeting or p.init or chosen!=old:
        return chosen
