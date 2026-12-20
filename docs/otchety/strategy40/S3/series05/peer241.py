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
        for key0 in ('flags','prev','leaders'):
            s.pop(key0,None)
    samples = s.setdefault('bars',[[] for _ in range(17)])
    for t in range(s.get('next',0),i):
        opening = {}
        for j in np.flatnonzero(d['fresh'][t]):
            for a in d['hour_o'][t,:,j]:
                if math.isfinite(a) and a>0:
                    opening[j] = a
                    samples[j].append(a)
                    break
    s['next'] = i
    if p.meeting:
        return p.base
    values = {j:np.round(a/max(samples[j][-126:]),12) for j,a in opening.items()
              if len(samples[j])>=126}
    morning = sorted(values,key=lambda j:(-values[j],j))[:3]
    r = set(morning)
    top = set(p.first[:3])
    u = pick(p)
    if key in 'DEF':
        return {'D':r&p.passed,'E':u,'F':r&u}[key]
    if key in 'AG':
        flags = s.setdefault('flags',{})
        invite = []
        for j in r|top:
            state = flags.get(j,0)
            if state==4:
                continue
            if (j in r and state&2 or j in top and state&1 or key=='G' and j in r&top):
                flags[j] = 4
                why[j] = 1
                if j in p.passed-old and j in p.first:
                    invite.append(j)
            else:
                flags[j] = state|(1 if j in r else 0)|(2 if j in top else 0)
        if not invite:
            return
        winner = min(invite,key=p.first.index)
        why[winner] = 2
        order = p.first+sorted(old-set(p.first))
        return {winner}|set([j for j in order if j in old][:2])
    if key in 'BI':
        last = s.setdefault('prev',{})
        answer = set()
        for j in top&set(opening):
            today = (opening[j],d['c'][i-1,j])
            col = int(key=='I')
            if j in last and j in p.passed and today[col]>last[j][col]:
                answer.add(j)
                why[j] = 2
            last[j] = today
        return answer
    strong = (s.get('leaders',set()) if key=='C' else set())|set(morning[:1])
    protected = strong&old&p.passed&set(p.first[3:])
    for j in protected:
        why[j] = 3
    kept = protected|set([j for j in p.first if j in u][:3-len(protected)])
    s['leaders'] = strong&old&kept
    return kept
