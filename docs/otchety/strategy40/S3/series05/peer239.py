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
    if 'spent' in s:
        return
    order = p.first+sorted(old-set(p.first))
    exit = [j for j in order if j in old-actual-pick(p)]
    if len(old)>=3 and not exit:
        return
    names = pick(p)-old
    if len(names)<2:
        return
    contest = []
    for j in names:
        if not d['hour_k'][i-1,-1,j]:
            continue
        path = d['hour_k'][:i,:,j].reshape(-1)
        cuts = np.flatnonzero(path[1:]&~path[:-1])+1
        if not len(cuts):
            continue
        k,b = divmod(int(cuts[-1]),9)
        if not math.isfinite(d['hour_c'][k,b,j]):
            continue
        l = i-1
        while l>0:
            day = d['hh'][l-1].round(12)
            seq = sorted((m for m,x in enumerate(day) if x>0 and math.isfinite(x)
                          and d['fresh'][l-1,m]),key=lambda m:-day[m])
            if j in seq[3:]:
                contest.append((j,l,k))
                break
            if j not in seq:
                break
            l-=1
    if len(contest)<2:
        return
    s['spent'] = True
    for j,l,k in contest:
        why[j] = 1
    contest.sort(key=lambda z:p.first.index(z[0]))
    if key in 'AG':
        contest = [v for v in contest if v[1]<v[2]]
    elif key in 'BI':
        contest = [v for v in contest if v[2]<v[1]]
        if key=='B':
            def high(j):
                prev = np.flatnonzero(d['fresh'][:i-1,j])
                return len(prev)>=126 and d['c'][i-1,j]>max(d['c'][prev[-126:],j])
            contest = [v for v in contest if high(v[0])]
    if not contest:
        return
    if key in 'CJ':
        contest.sort(key=lambda z:abs(z[2]-z[1]),reverse=key=='J')
    elif key!='D':
        contest.sort(key=lambda z:z[2 if key in 'FG' else 1],reverse=key in 'GBI')
    j = contest[0][0]
    team = set(old)
    if len(team)==3:
        team.remove(exit[-1])
        why[exit[-1]] = 3
    why[j] = 2
    return team|{j}
