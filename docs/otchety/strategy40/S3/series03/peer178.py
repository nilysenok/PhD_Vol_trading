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
        t = i-1
        g = held['H']
        def seen(day,j):
            return d['fresh'][day,j]
        def price(day,j):
            return np.round(d['c'][day,j],12)
        losers = set()
        if len(g)==3 and all(seen(t,j) and seen(t-1,j) for j in g):
            losers = {j for j in g if price(t,j)<price(t-1,j)}
        for k in 'AD':
            pending = s.get(k)
            if pending:
                if all(j in p.fresh for j in pending):
                    back = [j for j in pending if price(t,j)>=pending[j]]
                    if back:
                        del s[k]
                        j = min(back)
                        if len(back)==1 and j in p.active:
                            trace[k][i,j] = 1
                            out[k] = names
                        else:
                            trace[k][i,j] = 2
            elif losers and (k=='D' or len(losers)==3):
                s[k] = {j:price(t-1,j) for j in losers}
        keep = (g-losers)&p.active if len(losers)==2 else set()
        if 'watch' in s:
            j,target = s['watch']
            if j not in p.active&p.fresh or all(h in p.fresh and price(t,h)>=target[h] for h in target):
                del s['watch']
        elif keep:
            s['watch'] = min(keep),{j:price(t-1,j) for j in losers}
        def relative(start,end,j,team):
            def gain(x):
                return np.log(d['c'][end,x]/d['c'][start,x])
            return np.round(np.exp(gain(j)-sum(gain(x) for x in sorted(team))/3.),12)
        if len(losers)==3:
            lost = {j for j in p.fresh-g if seen(t-1,j) and relative(t-1,t,j,g)<1}
            s['loss'] = t-1,g.copy(),lost
        if now:
            for k,basket in [('B',{s['watch'][0]} if 'watch' in s else set()),('E',keep)]:
                result = set(names)
                for j in (basket&held[k]&p.passed&set(p.first))-names:
                    if len(result)==3:
                        result.remove(max(result,key=lambda x:p.first.index(x)))
                    result.add(j)
                    trace[k][i,j] = 1
                out[k] = result
            out['F'] = names
            out['C'] = set(names)
            if 'loss' in s:
                then,team,lost = s.pop('loss')
                for j in (names-held['C'])&lost:
                    if team<=p.fresh and relative(then,t,j,team)>=1:
                        trace['C'][i,j] = 1
                    else:
                        trace['C'][i,j] = 2
                        out['C'].discard(j)
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
