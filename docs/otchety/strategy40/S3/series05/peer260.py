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
        s.update(names=set(p.base),lost={},confirm=set(),before=set(p.first[:3]))
        return p.base
    if not s:
        return
    v = set(old)
    queue = []
    for j in sorted(s['names']):
        if j not in p.first:
            continue
        price = j not in p.first[:3]
        rate = j not in p.passed
        code = int(price)*2+int(rate)
        if key in ('J','C'):
            if j in actual:
                s['confirm'].discard(j)
                continue
            if price:
                s['confirm'].add(j)
            elif key=='J' or j in s['before']:
                s['confirm'].discard(j)
            if rate or j in s['confirm']:
                v.discard(j)
                if j in old:
                    why[j] = code
            elif j not in old:
                v.add(j)
                why[j] = 4
        elif j in old:
            if key in ('I','B'):
                if price:
                    s['lost'].setdefault(j,i)
                else:
                    s['lost'].pop(j,None)
                if rate and price:
                    queue.append(j)
            elif ((key=='A' and rate and j not in actual) or (key=='G' and rate)
                  or (key=='F' and code and j not in actual) or (key=='D' and code)
                  or (key=='E' and code==3)):
                v.remove(j)
                why[j] = code
    if queue:
        choice = min(queue,key=s['lost'].get) if key=='B' else min(queue)
        why[queue] = 5
        why[choice] = 3
        v.remove(choice)
    s['before'] = set(p.first[:3])
    if v!=old:
        return v
