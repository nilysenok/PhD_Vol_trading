"""Chronological admission after a previously observed two-name leadership spell."""
import numpy as np


def levels(g):
    low = g['l'].reshape(-1,9,17).min(1)
    close = np.where(np.isfinite(low),g['c'][8::9],np.nan)
    lost = np.zeros_like(close,bool)
    for i in range(5,len(close)):
        lost[i] = close[i]<low[i-5:i].min(0)
    return close,lost


def plan(g):
    c,lost = levels(g)
    seats = g['right'][::9]
    k = g['k'][8::9]
    out = {key:np.zeros_like(g['k']) for key in 'ABCH'}
    for j in range(17):
        active = False
        for t in range(len(g['k'])):
            d = t//9
            if not seats[d,j] or not g['k'][t,j]:
                active = False
                continue
            if not np.isfinite(g['o'][t,j]):
                if active:
                    for mask in out.values():
                        mask[t,j] = mask[t-1,j]
                continue
            if not active:
                begin = None
                others = np.flatnonzero(seats[d])
                group = [a for a in others if a!=j]
                if len(group)==2:
                    i = d-1
                    while i>=0 and seats[i,others].all() and not k[i,group].all():
                        i -= 1
                    while i>=0 and seats[i,others].all() and k[i,group].all():
                        begin = i
                        i -= 1
                flags = dict.fromkeys(out,begin is None)
                active = True
            if begin is not None and not seats[d,others].all():
                flags = dict.fromkeys(out,True)
                begin = None
            if begin is not None:
                day = d-1
                if not k[begin:d,group].all():
                    flags['H'] = True
                    v = c[day]/c[begin]
                    a,b = group
                    if np.isfinite(v[others]).all():
                        flags['A'] |= v[j]>(v[a]+v[b])/2
                        if k[day,b]:
                            a,b = b,a
                        if k[day,a]!=k[day,b] and v[b]<v[a]:
                            r = c[begin:d,j]/np.sqrt(c[begin:d,a]*c[begin:d,b])
                            flags['B'] |= len(r)>1 and r[-1]>np.nanmax(r[:-1])
                        else:
                            flags['B'] = True
                    tests = []
                    for x in group:
                        first = np.where(lost[begin:d,x])[0]
                        if len(first):
                            tests.append((first[0],x))
                    if len(tests)==1:
                        flags['C'] = True
                    elif len(tests)==2 and tests[0][0]!=tests[1][0]:
                        flags['C'] |= not k[day,min(tests)[1]]
            for key in out:
                out[key][t,j] = flags[key]
    return out
