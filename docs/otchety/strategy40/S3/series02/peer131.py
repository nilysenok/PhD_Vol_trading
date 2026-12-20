import numpy as np


def plan(g):
    k = g['right']&g['k']
    d = {name:k.copy() for name in 'AHBGCJ'}
    for j in range(17):
        c = g['c'][:,j].reshape(-1,9)
        first = g['o'][::9,j]
        ok = ~np.isnan(c).any(1)
        ends = np.flatnonzero(np.isfinite(c[:,8]))
        limits = np.r_[0,ends*9+8,len(k)]
        d['C'][:limits[1],j] = False
        d['J'][:limits[1],j] = False
        for i,day in enumerate(ends):
            s = slice(limits[i+1],limits[i+2])
            if not ok[day] or c[day,0]<first[day]*1.003:
                d['J'][s,j] = d['C'][s,j] = False
            elif not c[day,0]<c[day,4]<c[day,8]:
                d['C'][s,j] = False
            if day and ok[day-1:day+1].all():
                if c[day,8]<=c[day-1,8]:
                    d['B'][s,j] = False
                if c[day,0]<=c[day-1,0]:
                    d['G'][s,j] = False
        steps = np.diff(np.r_[0,k[:,j],0])
        for a,b in zip(np.flatnonzero(steps>0),np.flatnonzero(steps<0)):
            if b%9==8:
                continue
            days = np.arange((a+8)//9,b//9)
            days = days[ok[days]]
            if not len(days):
                continue
            stop = b
            while (stop<len(k) and not k[stop,j] and g['right'][stop,j] and
                   not (stop%9==8 and np.isfinite(g['c'][stop,j]))):
                stop += 1
            for name,start in [('H',first),('A',c[:,0])]:
                v = np.log(c[days,8]/start[days])
                if np.round(v.sum(),12)>0:
                    d[name][b:stop,j] = True
    return d
