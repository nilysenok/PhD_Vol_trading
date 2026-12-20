"""Reconcile quantity restrictions against independent historical observations."""
from fractions import Fraction
from statistics import median
import numpy as np
from .verify_day import clock_rows,ordinary,observations


def base(p,sig):
    def generate():
        for h,z,sc,masks in clock_rows(p):
            yield h,z,sc['A'],[masks[0]]*4
    return ordinary(p,sig,generate())


def verify287(p,sig):
    entry=base(p,sig)
    old=np.zeros(p.close.shape[:2],int)
    for t,y,scale,hit in observations(p):
        old[hit&(old==0)]=t+3
    def ceiling(k,i,j,cfg,normal):
        if k=='D' or not normal:
            return normal
        def value(t,h):
            px=p.high if cfg.upper else p.low
            return px[t,j,h]*p.volume[t,j,h]
        if k=='C':
            end=entry[k][i-p.first,j]
            return normal if all(sum(value(i,u) for u in range(h-3,h))>=3*float(normal)
                                 for h in (end,end-3)) else 0
        n=20 if k=='A' else 5
        v=[]
        for t in range(i-1,i-1-(40 if k=='A' else 120),-1):
            if k=='B' and not old[t,j]:
                continue
            h=8 if k=='A' else old[t,j]+cfg.delay
            if np.isfinite(p.close[t,j,-1]+p.open[t,j,h]):
                v.append(value(t,h))
                if len(v)==n:
                    threshold=median(v) if k=='A' else sorted(v)[1]
                    return min(normal,Fraction(str(threshold)))
        return 0 if k=='A' else normal
    p.verify_ceiling=ceiling
    return entry
