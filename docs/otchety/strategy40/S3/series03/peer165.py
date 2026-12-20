from roles3 import check,pick
import numpy as np


def collect(d):
    o,q = d['hour_o'],d['hour_c']
    c,f = d['c'],d['fresh']
    history = {j:[] for j in range(c.shape[1])}
    counts = {k:np.zeros_like(c,int) for k in ('A','robust','B','C','noB','noC','banB','banC')}
    def rate(values):
        return np.round(values[-1]/max(values[-126:]),12)
    def ends(day,j):
        if not (np.isfinite(q[day,0,j]) and np.isfinite(q[day,8,j])):
            return None
        prices = list(c[:day,j][f[:day,j]][-125:])
        if len(prices)<125:
            return None
        return [(-rate(prices+[q[day,h,j]]),j) for h in (0,8)]
    def modified(begin,end,j,remove):
        before = list(c[:begin,j][f[:begin,j]][-126:])
        factor = 1.
        for u in range(begin,end):
            if not f[u,j] or not np.isfinite(o[u,0,j]+q[u,0,j]):
                return None
            if remove:
                factor *= q[u,0,j]/o[u,0,j]
            before.append(c[u,j]/factor)
        if len(before)<126:
            return None
        return -rate(before),j
    def step(p,held,s,initial,now):
        if not now:
            return {}
        i,t = p.day,p.day-1
        base = pick(p)
        out = {k:base.copy() for k in 'ABCDEF'}
        if not initial:
            for k,idx in (('A',1),('D',0)):
                def ratio(j):
                    return np.round(sum(z[idx] for z in history[j])/max(1,len(history[j])),12)
                out[k] = set(sorted(p.first,key=lambda j:-ratio(j))[:3])&p.passed
            for k in 'BCEF':
                for a,b in zip(sorted(held[k]-base),sorted(base-held[k])):
                    ok = None
                    if k in 'BE':
                        for j in reversed(range(125,i)):
                            u,v = ends(j,a),ends(j,b)
                            if u is not None and v is not None:
                                ok = v[1]<u[1] and (k=='E' or v[0]<u[0])
                                break
                    else:
                        u,v = [modified(s['last'],i,j,k=='C') for j in (a,b)]
                        if u is not None and v is not None:
                            ok = v<u
                    if k in 'BC':
                        if ok is None:
                            counts['no'+k][i,a] = 1
                        else:
                            counts[k][i,a] = 1
                            counts['ban'+k][i,a] = int(not ok)
                    if ok is not None and not ok:
                        out[k].discard(b)
                        out[k].add(a)
        for j in p.first:
            if not np.isfinite(o[t,:,j]+q[t,:,j]).all():
                continue
            old = list(c[:t,j][f[:t,j]][-125:])
            if len(old)<125:
                continue
            stable = j in base
            if stable:
                for h in range(9):
                    val = rate(old+[c[t,j]/(q[t,h,j]/o[t,h,j])])
                    trial = sorted(p.first,key=lambda u:(-val if j==u else -p.x[u],u))
                    if j not in trial[:3]:
                        stable = False
                        break
            history[j].append((int(j in base),int(stable)))
            counts['A'][i,j] = 1
            counts['robust'][i,j] = int(stable)
        s['last'] = i
        return out
    r,m = check(d,'ABCDEF',step)
    return r,m,counts


def schedule(d):
    return collect(d)[:2]
