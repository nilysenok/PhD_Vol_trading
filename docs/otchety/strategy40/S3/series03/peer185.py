import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        if initial:
            return dict.fromkeys(trace,names)
        party = set()
        for j in set(p.first)&p.passed:
            if all(d['fresh'][i-3:i,j]):
                a,b,c = np.round(d['c'][i-3:i,j],12)
                if a>=b and b<c:
                    party.add(j)
        def vote(group):
            return len(group)>=2 and bool(group&p.active)
        if vote(party):
            out['D'] = names
            for j in party:
                trace['D'][i,j] = 1
            if all(vote(party-{j}) for j in party):
                out['A'] = names
                trace['A'][i] = trace['D'][i]
        if now:
            scores = {j:np.round(np.log(p.close[j]/d['c'][i-6,j]),12) for j in p.y}
            for k in ('B','E'):
                values = sorted(scores.values())
                if k=='B' and values and values[-1]>0:
                    values.pop()
                out[k] = set(names)
                for j,y in zip(sorted(held[k]-names),sorted(names-held[k])):
                    can = False
                    if j in scores and y in scores and values:
                        avg = np.round(sum(values)/len(values),12)
                        can = scores[y]>max(0.,avg) and scores[j]<=avg
                    trace[k][i,y] = 1 if can else 2
                    if not can:
                        out[k] = (out[k]-{y})|{j}
            for k in 'CF':
                out[k] = set(names)
                for j in set(p.first[2:3])&names:
                    def passes(ids):
                        return sum(1 if y in p.active and p.y[y]>=1 else -1 for y in ids)>0
                    rest = set(p.y)-{j}
                    ok = passes(rest)
                    if k=='C':
                        ok = ok and all(passes(rest-{x}) for x in held[k]&rest)
                    trace[k][i,j] = 1 if ok else 2
                    if not ok:
                        out[k].remove(j)
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
