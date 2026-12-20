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
        if len(p.base)==3:
            s['order'] = [j for j in p.first if j in p.base]
        return p.base
    daily = pick(p)
    if key=='D':
        return daily
    if not s:
        return
    leader,next_name,third = s['order']
    if key in 'CJ':
        if leader not in actual:
            return
        from daily3 import view
        prev = view(d,i-1)
        if leader in prev.first and leader in p.first:
            old_lower = prev.first[prev.first.index(leader)+1:]
            earlier = p.first[:p.first.index(leader)]
            for who in (next_name,third):
                if who in old_lower and who in earlier:
                    if key=='J' or (p.x[who],-who)>(prev.x[leader],-leader):
                        why[who] = 4
                        s.clear()
                        return {leader}|set([j for j in p.first if j in daily-{leader}][:2])
        return
    if 'replacement' in s:
        who = s['replacement']
        if key!='F' and 1 not in fills[-9:,who]:
            return
        why[who] = 3
        s.clear()
        return daily
    if 'vacant' not in s:
        trigger = leader not in actual and -1 in fills[-9:,leader]
        if key=='G':
            trigger = not d['hour_k'][i-1,-1,leader]
        if not trigger:
            return
        why[leader] = 1
        if key in 'AEG':
            s.clear()
            return daily if key=='E' else daily-{leader}
        s['vacant'] = True
    team = {next_name,third}
    for j in p.first:
        if j in daily-actual-p.base:
            if key=='I' and third not in daily:
                team.remove(third)
            s['replacement'] = j
            team.add(j)
            why[j] = 2
            break
    if team!=old:
        return team
