import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        if not now:
            return out
        first = p.first[:3]
        history = s.setdefault('history',[])
        last = s.get('leader')
        s['leader'] = p.lead
        if initial:
            history.append(set(first))
            return dict.fromkeys(trace,names)
        out['D'] = names
        if {last,p.lead}<=held['H']:
            if names!=held['A']:
                trace['A'][i,p.lead] = 1
        else:
            out['A'] = names
        for k in 'BE':
            out[k] = names.copy()
            owners = held[k]&p.active&p.passed&set(p.y)-set(first)
            for j in sorted(owners,key=lambda a:(-p.y[a],a)):
                choices = [x for x in first if x in p.y and p.y[j]>p.y[x] and
                           (k=='E' or not any({x,j}<=h for h in history))]
                if choices:
                    trace[k][i,choices[0]] = 1
                    out[k] = {j}|set([x for x in first if x in names][:2])
                    break
        history.append(set(first))
        def beginnings(group):
            result = set()
            for j in group&p.active&p.fresh:
                for t in range(i-2,-1,-1):
                    if not d['fresh'][t,j]:
                        break
                    if not d['k'][t,j]:
                        result.add(t+1)
                        break
            return result
        def score(group):
            return sum(int(round(p.x[j]*1e12)) for j in group&p.passed&set(p.first))
        for k in 'CF':
            available = len(beginnings(names)-beginnings(held[k])) if k=='C' else len(names&p.active)
            if available>=2 and score(names)>score(held[k]):
                out[k] = names
                for x in names-held[k]:
                    trace[k][i,x] = 1
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
