import numpy as np


def plan(f,g):
    reserve = np.zeros_like(g['k'])
    out = {k:g['k']&g['right'] for k in 'ABC'}
    for t in range(len(f.ds)):
        if f.reset[t]:
            choice = None
            if f.row[t] and f.seat[t].sum()<3:
                for j in sorted(range(17),key=lambda j:-f.hh[t-1,j]):
                    if not f.seat[t,j] and f.passed[t-1,j] and np.isfinite(f.hh[t-1,j]):
                        choice = j
                        break
        if choice is not None:
            reserve[9*t:9*t+9,choice] = True
    for j in range(17):
        a,b,d = False,0,False
        for t,live in enumerate(g['k'][:,j]):
            if t==0 or g['month'][t-1]!=g['month'][t]:
                b = 0
            if g['end'][t] and np.isfinite(g['c'][t,j]):
                a = d = False
                if t>=53 and np.isfinite(g['c'][t-53:t+1,j]).all():
                    v = g['c'][t-45:t+1:9,j]
                    ret = np.log(v[5]/v[0])
                    a = ret>.001 and sum(x<y for x,y in zip(v,v[1:]))>=3
                    i = t//9
                    if all(g['aligned'][i-5:i+1]):
                        idx = g['lag_index']
                        d = v[3]<v[4]<v[5] and ret>np.log(idx[i]/idx[i-5])
            if reserve[t,j] and live:
                if not t or not g['k'][t-1,j]:
                    b += 1
                out['A'][t,j],out['B'][t,j],out['C'][t,j] = a,b>=2,d
    return reserve,out
