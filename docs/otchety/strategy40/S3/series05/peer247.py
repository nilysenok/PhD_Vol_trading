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
        return p.base
    today = pick(p)
    if key=='D':
        return today
    if 'done' in s:
        return
    if 'pair' in s:
        prev,new = s['pair']
        if key in 'AG':
            on = d['hour_k'][i-2,8,prev]
            turned = False
            for z in d['hour_k'][i-1,:,prev]:
                if z and not on:
                    turned = True
                on = z
            if not on or not turned and key=='A':
                return
            who = prev
            team = old-{new}
        else:
            team = set(old)
            wins = []
            for v in (prev,new):
                if v not in p.first or v not in p.passed:
                    continue
                pairs = [(a,b) for a,b in zip(d['hour_o'][i-1,:,v],d['hour_c'][i-1,:,v])
                         if math.isfinite(a) and math.isfinite(b)]
                if not pairs:
                    continue
                prices = [q for pair in pairs for q in pair] if key=='B' else [d['c'][i-1,v]]
                if all(q>s['price'][v] for q in prices):
                    wins.append(v)
            if not wins:
                return
            who = min(wins,key=p.first.index)
        s['done'] = True
        why[who] = 4
        return team|{who}
    lost = p.base-today-actual
    if key=='C':
        from daily3 import view
        lost = lost&pick(view(d,i-1))
    a = next((v for v in reversed(p.first) if v in lost),None)
    b = next((v for v in p.first if v in today-p.base-actual),None)
    if a is None or b is None:
        return
    team = old-{a}
    why[a] = 1
    if key in 'AGBI':
        s['pair'] = a,b
        s['price'] = {j:d['c'][i-1,j] for j in (a,b)}
    else:
        s['done'] = True
    if key in 'AGE':
        team.add(b)
        why[b] = 2
    if key in 'CJ':
        for j in p.first:
            if j in p.passed-today-p.base-actual:
                team.add(j)
                why[j] = 3
                break
    return team
