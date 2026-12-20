import math
import numpy as np
from daily3 import pick

LIVE = 'C'


def review(d,p,key,s,old,held,fills,why):
    i = p.day
    actual = set(np.flatnonzero(held[-1]))
    if p.meeting:
        new = set(p.pace[:3])&p.passed
        prev = s.get('offer',set())
        start = s.get('since',9*i)
        s.clear()
        s.update(offer=new,since=i*9)
        if len(new|prev)!=6:
            return new
        if key=='D':
            for y in new:
                why[y] = 1
            return new
        if key=='A':
            s['prev'] = prev
            return new
        if key=='B':
            s['org'] = p.lead
            return prev
        if key=='E':
            s['prior'] = prev
            s['count'] = 1
        else:
            s['hold'] = {}
            for j,y in zip(sorted(prev),sorted(new)):
                if j not in p.active:
                    continue
                win = key=='F'
                last = None
                if not win:
                    for t in range(start,len(fills)):
                        if not fills[t,j]:
                            continue
                        op = d['hour_o'][t//9,t%9,j]
                        if fills[t,j]>0:
                            last = op
                        elif last is not None:
                            if round(math.log(op/last)-.001,10)>0:
                                win = True
                            last = None
                if win:
                    why[j] = 4
                    s['hold'][j] = y
    target = s['offer']
    if 'prev' in s:
        group = target|s['prev']
        def points(ids):
            return sum(round(p.y[j]*1e12) for j in ids)
        if group<=set(p.y) and points(s['prev'])>points(target):
            back = [j for j in p.pace if j in group][:3]
            for j in back:
                why[j] = 2
            s.pop('prev')
            return set(back)&p.passed
    if 'org' in s and p.price:
        if [p.price[0],p.pace[0]].count(s['org'])==1:
            for j in target:
                why[j] = 3
            s.pop('org')
            return target
    if 'count' in s and s['count']<=3:
        q = s['count']
        s['count'] += 1
        return set(sorted(s['prior'])[q:]+sorted(target)[:q])
    if 'hold' in s:
        hold = s['hold'] = {j:y for j,y in s['hold'].items() if j in p.active}
        desired = (target-set(hold.values()))|set(hold)
        if p.meeting or desired!=old:
            return desired
