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
        s.clear()
        if key in 'CFJ':
            before = old-p.base
            after = p.base-old
            seq = p.first+sorted((before|after)-set(p.first))
            for k,j in zip(sorted(before,key=seq.index),sorted(after,key=seq.index)):
                if k in actual and (key=='J' or d['hour_k'][i-1,8,k]):
                    s[k] = j
                    why[j] = 1
        return p.base
    team = set(old)
    bought = set(np.where(fills[-9:]>0)[1])
    if key in 'CFJ':
        for k,j in s.items():
            if j in bought|actual or key=='F' and d['hour_k'][i-1,8,j]:
                continue
            if key=='J' or all(d['hour_k'][i-1,:,k]):
                team.remove(j)
                team.add(k)
                why[j],why[k] = 2,3
        s.clear()
    else:
        held_before = s.setdefault('ever',set())
        held_before.update(bought)
        if key in 'AG':
            levels = s.setdefault('limits',{})
            for j in p.base-held_before-actual:
                if j in levels:
                    if key=='A' and j not in old and d['fresh'][i-1,j] and d['c'][i-1,j]>=levels[j]:
                        team.add(j)
                        why[j] = 2
                    continue
                for b,expired in enumerate(p.expired[-9:,j]):
                    if not expired:
                        continue
                    u = (i-1)*9+b
                    prior = [t for t in range(u-3,u) if p.orders[t,j]==1 and
                             t+(2 if t%9<8 else 1)+d['entry_delay']-1==u]
                    t, = prior
                    levels[j] = d['hour_c'][t//9,t%9,j]
                    team.remove(j)
                    why[j] = 1
                    break
        else:
            from daily3 import view
            removed = old&p.base&set(view(d,i-1).first[:3])-set(p.first[:3])
            if key in 'BI':
                removed -= actual|held_before
            spent = s.setdefault('used',set())
            removed -= spent
            spent.update(removed)
            for j in removed:
                team.remove(j)
                why[j] = 1
            if key in 'BE':
                for j in [v for v in p.first if v in pick(p)-old][:len(removed)]:
                    team.add(j)
                    why[j] = 2
    if team!=old:
        return team
