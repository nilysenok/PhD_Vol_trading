"""Alternative daily scan from the known previous session."""
import numpy as np
import peer70


def plan(f,g):
    m = peer70.execute(g['o'],g['k'],g['right'],g['month'],1,1,False)
    k = g['k']
    choice = {key:np.zeros_like(f.seat) for key in 'ABCH'}
    latest = np.full(17,-1)
    for d in np.flatnonzero(f.row):
        if f.reset[d]:
            current = np.flatnonzero(f.seat[d]).tolist()
            options = [j for j in range(17) if len(current)<3 and j not in current
                       and f.passed[d-1,j] and np.isfinite(f.hh[d-1,j])]
            options.sort(key=lambda j:(-f.hh[d-1,j],j))
            orders = dict(H=options[0]) if options else {}
            latest[:] = -1
            keep = k[d*9-1].copy()
            pending = set(np.flatnonzero((m['held'][d*9-1]>0)&f.seat[d-1]&~f.seat[d]))
        else:
            for t in range(9*d-9,9*d):
                latest[k[t]&~k[t-1]] = t
                latest[~k[t]] = -1
                keep &= k[t]
            if 'A' not in orders:
                valid = [j for j in options if latest[j]>=0]
                if valid:
                    orders['A'] = sorted(valid,key=lambda j:latest[j])[0]
            if any(-1 in m['fills'][9*d-9:9*d,j] for j in pending):
                pending.clear()
                valid = [j for j in options if keep[j]]
                if valid:
                    orders['B'] = valid[0]
        if len(current)==2 and 'C' not in orders and d>=3:
            for j in options:
                test = current+[j]
                if not k[9*d-1,j] or not all(f.fresh[h,x] for h in range(d-3,d) for x in test):
                    continue
                count = [sum(f.close[h,x]>f.close[h-1,x] for x in test) for h in [d-2,d-1]]
                if count[0]<count[1]:
                    orders['C'] = j
                    break
        for label,j in orders.items():
            choice[label][d,j] = True
    return {name:np.repeat(x,9,axis=0) for name,x in choice.items()}
