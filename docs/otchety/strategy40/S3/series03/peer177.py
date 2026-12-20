import numpy as np
from roles3 import check,pick


def collect(d):
    trace = {k:np.zeros_like(d['hh'],int) for k in 'ABCDEF'}
    def update(p,held,s,initial,now):
        i = p.day
        names = pick(p)
        out = {}
        def suffix(j):
            total = 0
            for t in range(i-1,i-7,-1):
                if not (d['fresh'][t,j] and np.isfinite(d['hh'][t,j]) and np.round(d['hh'][t,j],12)>0
                        and all(np.isfinite(d['hour_c'][t,:,j])) and all(np.isfinite(d['hour_o'][t,:,j]))):
                    break
                total += 1
            return total
        length = {j:suffix(j) for j in p.first}
        ok = {j for j in length if length[j]==6}
        if now:
            out['D'] = out['E'] = pick(p,ok)
            out['F'] = out['C'] = names
            q = set(ok)
            if ok and not initial:
                for j in p.active&set(p.first)-ok:
                    if length[j]<2:
                        continue
                    def change(z):
                        return np.round(p.close[z]/d['c'][i-length[j],z],12)
                    if all(change(j)>change(z) for z in ok):
                        q.add(j)
                        trace['A'][i,j] = 1
                    else:
                        trace['A'][i,j] = 2
            out['A'] = pick(p,q)
            s['invited'] = s.get('prev',ok)&ok
            s['later'] = {j:p.close[j] for j in ok-s['invited']}
            for j in s['later']:
                trace['E'][i,j] = 1
            out['B'] = pick(p,s['invited'])
            s['prev'] = ok
        else:
            s['invited'].intersection_update(ok)
            add = False
            for j,c in list(s['later'].items()):
                if j not in ok:
                    del s['later'][j]
                elif np.round(p.close[j],12)>np.round(c,12):
                    del s['later'][j]
                    s['invited'].add(j)
                    trace['B'][i,j] = 1
                    add = True
            if add:
                out['B'] = pick(p,s['invited'])
        if ok and not initial:
            def best(day):
                return min(ok,key=lambda j:(-np.round(d['hh'][day,j],12),j))
            j = best(i-1)
            if j in p.passed-s['yesterday']:
                for k in 'CF':
                    result = set(out.get(k,held[k]))
                    if j in result:
                        continue
                    if k=='C' and best(i-2)!=j:
                        trace[k][i,j] = 2
                        continue
                    if len(result)==3:
                        result.remove(max(result,key=lambda z:(-p.x[z] if z in p.first else np.inf,z)))
                    result.add(j)
                    out[k] = result
                    trace[k][i,j] = 1
        s['yesterday'] = ok
        return out
    r,m = check(d,'ABCDEF',update)
    return r,m,trace


def schedule(d):
    return collect(d)[:2]
