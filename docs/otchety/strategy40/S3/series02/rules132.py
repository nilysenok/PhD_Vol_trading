"""Admission once per episode. Observe all gaps on the real calendar."""
import numpy as np


def plan(g):
    o,c,l = g['o'],g['c'],g['l']
    n,m = o.shape
    d = {key:np.zeros_like(o,bool) for key in 'ABCHGJ'}
    for j in range(m):
        until = -1
        found = False
        for t in range(n):
            h = t%9
            if h==0:
                late = (t>=18 and np.isfinite(c[t-9:t,j]).all() and
                        o[t-9,j]>=1.005*c[t-10,j] and c[t-1,j]<=o[t-9,j])
                if t and o[t,j]<=.995*c[t-1,j]:
                    until,price,found = t+18,c[t-1,j],False
                sequence = t>=18 and (o[t,j]-c[t-1,j])*(o[t-9,j]-c[t-10,j])>0
                easy = strict = not sequence
            if until>t:
                if not found and c[t,j]>=price:
                    low,found = l[t,j],True
                elif found and l[t,j]>low:
                    until = -1
            if sequence:
                b = t-h
                easy |= c[t,j]>=o[b-9,j]
                strict |= c[t,j]>=max(o[b-9,j],c[b-1,j])
            if not (g['k'][t,j] and g['right'][t,j]):
                continue
            flags = [until<=t,not late or h<3,strict,until<=t or found,not late or h>=6,easy]
            for (key,out),allow in zip(d.items(),flags):
                out[t,j] = (t>0 and out[t-1,j]) or (allow and np.isfinite(c[t,j]))
    return d
