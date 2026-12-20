import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        active = set(p.first)&p.active
        admit = set(p.first)&p.passed
        if initial:
            s.update(positive=active,available=len(admit))
            if p.lead is not None:
                s['meeting'] = len(active)
            return dict.fromkeys(trace,names)
        for k in trace:
            if k in 'AD':
                if now:
                    prior = s.get('meeting') if k=='A' else len(s['positive'])
                    accept = 'meeting' not in s or len(active)<prior
                    trace[k][i,p.lead] = 1 if accept else 2
                    if accept:
                        out[k] = names
            elif k in 'BE':
                if len(s['positive'])>=9 and len(active)<=8:
                    ranked = [j for j in p.first if j in held[k]&active&admit]
                    s[k] = dict(anchor=set(ranked[:1]),start=len(active),recovered=set(),given=0)
                    out[k] = set(ranked[:1])
                    trace[k][i,0] = 3
                elif k in s:
                    q = s[k]
                    q['recovered'].update(active-s['positive'])
                    available = len(q['recovered']) if k=='B' else len(active)-q['start']
                    amount = min(2,available)
                    if amount>q['given']:
                        q['given'] = amount
                        new = [j for j in p.first if j in names-q['anchor']]
                        out[k] = q['anchor']|set(new[:amount])
                        trace[k][i,0] = amount
                        if amount==2:
                            del s[k]
                elif now:
                    out[k] = names
            else:
                wait = s.get(k,False) or len(admit)<s['available']
                if wait:
                    best = [j for j in p.first if j in admit]
                    tied = [j for j in best if p.x[j]==1]
                    if tied and best[0]==tied[0]:
                        j = best[0]
                        fresh = d['fresh'][i-2,j] and 0<np.round(d['hh'][i-2,j],12)<1
                        if k=='F' or len(tied)==1 and fresh:
                            out[k] = names
                            wait = False
                            trace[k][i,j] = 1
                elif now:
                    out[k] = names
                s[k] = wait
        if now:
            s['meeting'] = len(active)
        s.update(positive=active,available=len(admit))
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
