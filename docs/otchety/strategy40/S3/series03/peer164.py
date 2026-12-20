import numpy as np
from roles3 import check,pick


def collect(d):
    history,first,beats = {},{},{}
    tally = {k:np.zeros_like(d['hh'],int) for k in ('A','B','C','askedA','askedB')}
    def near(rank,j):
        if j in rank[1:-1]:
            i = rank.index(j)
            return {rank[i-1],rank[i+1]}
        return set()
    def choose(p,held,s,initial,now):
        for j in range(len(p.x)):
            if j not in p.active:
                history[j],first[j],beats[j] = [],set(),set()
            else:
                history.setdefault(j,[])
                previous = first.setdefault(j,set())
                hits = beats.setdefault(j,set())
                if j in p.first:
                    hits.update(z for z in previous if z in p.first and p.x[z]<p.x[j])
                if p.first:
                    previous.add(p.first[0])
        if not now:
            return {}
        base = pick(p)
        out = {k:base.copy() for k in 'ABCDEF'}
        if not initial:
            for j in base-held['A']:
                tally['askedA'][p.day,j] = 1
                matches = [z for who,z in history[j] if who==p.lead and len(z)==3 and
                           len(base)==3 and z-{j}!=base-{j}]
                tally['A'][p.day,j] = len(matches)
                if not matches:
                    out['A'].discard(j)
            out['D'] = {j for j in base if j in held['D'] or history[j]}
            for key in ('B','E'):
                last = next((v for v in reversed(p.first) if v in held[key]),None)
                fresh = base-held[key]
                if fresh and last is not None and last not in base:
                    a = near(s['order'],last)
                    b = near(p.first,last)
                    ok = bool(a and b)
                    if key=='B':
                        ok = len(a|b)==4
                        tally['askedB'][p.day,last] = 1
                        tally[key][p.day,last] = int(ok)
                    if not ok:
                        out[key].remove(max(fresh,key=p.first.index))
                        out[key].add(last)
            order = sorted(p.first,key=lambda j:-len(beats[j]))
            out['C'] = p.passed&set(order[:3])
            for j in out['C']:
                tally['C'][p.day,j] = len(beats[j])
            active = sorted(p.first,key=lambda j:j not in p.active)
            out['F'] = p.passed&set(active[:3])
        for j in base&p.active:
            history[j].append((p.lead,base))
        s['order'] = p.first
        return out
    r,m = check(d,'ABCDEF',choose)
    return r,m,tally


def schedule(d):
    return collect(d)[:2]
