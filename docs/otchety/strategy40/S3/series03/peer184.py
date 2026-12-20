import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        if initial:
            s.update(since=i-1,log={j:[] for j in range(17)},live={},series={})
            return dict.fromkeys(trace,names)
        t = i-1
        raw = {j:np.log(d['c'][t,j]/d['c'][t-1,j]) for j in p.fresh if d['fresh'][t-1,j]}
        mid = np.median(list(raw.values())) if raw else -np.inf
        s['series'][t] = mid
        for j in range(17):
            if j not in raw:
                s['log'][j].clear()
                s['live'].pop(j,None)
            elif j in p.active:
                if not d['k'][t-1,j]:
                    s['live'][j] = []
                if j in s['live']:
                    s['live'][j].append(raw[j]-mid)
            elif j in s['live']:
                s['log'][j].append(np.round(sum(s['live'].pop(j)),12))
        if now:
            a = s['since']
            drop = max(range(a+1,t+1),key=lambda u:np.round(s['series'][u],12))
            def path(j):
                if not all(d['fresh'][a:t+1,j]):
                    return
                return [np.log(d['c'][u,j]/d['c'][u-1,j]) for u in range(a+1,t+1)]
            for k in trace:
                old = held[k]
                plan = names.copy()
                order = {}
                for j,y in zip(sorted(old-names),sorted(names-old)):
                    first,next_ = path(j),path(y)
                    valid = first is not None and next_ is not None
                    if k in ('B','E'):
                        score = -np.inf
                        if valid:
                            vals = [u-v for u,v in zip(next_,first)]
                            if k=='B':
                                vals.pop(drop-a-1)
                            score = np.round(sum(vals),12)
                        order[j,y] = score
                        plan = (plan-{y})|{j}
                        continue
                    if k in ('A','D'):
                        allow = False
                        if valid:
                            steps = next_[:]
                            if k=='A' and max(steps)>0:
                                steps.remove(max(steps))
                            allow = np.round(sum(steps)-sum(first),12)>0
                    else:
                        past = s['log'][y]
                        n = 0
                        for z in reversed(past):
                            if z<0:
                                break
                            n += int(z>0)
                        allow = (n if k=='C' else len(past))>=2
                    trace[k][i,y] = 1 if allow else 2
                    if not allow:
                        plan = (plan-{y})|{j}
                if k in 'BE':
                    s[k] = sorted(order,key=lambda pair:(-order[pair],pair))
                out[k] = plan
            s['since'] = t
        for k in ('B','E'):
            if s.get(k):
                j,y = s[k].pop(0)
                out[k] = (out.get(k,held[k])-{j})|{y}
                trace[k][i,y] = 1
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
