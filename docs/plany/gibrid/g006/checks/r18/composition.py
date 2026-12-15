"""PIT snapshot from exact personal last sessions; never searches an older common day."""
from math import isfinite
from fractions import Fraction as Q
from numeric import binary
from math18 import total

NAMES=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
BREAK='2015-01-20'

def snapshot(histories,s,start,params_ready=True):
    if set(histories)!=set(NAMES):raise ValueError('fixed17 roster required')
    previous={}
    for n in NAMES:
        rows=histories[n]
        dates=[r['date']for r in rows]
        if dates!=sorted(set(dates)):raise ValueError('personal dates not unique/sorted')
        selected=[r for r in rows if r['date']<s]
        previous[n]=selected[-1]if selected else None
    u={n:r['date']if r else None for n,r in previous.items()}
    ds=set(u.values());ready=bool(params_ready and len(ds)==1 and None not in ds)
    d=next(iter(ds))if ready else None
    ready=bool(ready and d>=start)
    if ready:
        for n,r in previous.items():
            y=float(r['rv'])
            if not isfinite(y)or y<=0 or(n=='IRAO'and d==BREAK):ready=False;break
    if not ready:return dict(ready_T=False,last_u=u,d=None,z=None,z_next=None,raw_sum=None,rounded_sum=None)
    shares={}
    for n in NAMES:
        row=previous[n]
        if 'jump'not in row:raise ValueError('STOP_INPUT missing ready Jmp')
        y,j=binary(row['rv']),binary(row['jump'])
        if j<0 or j>y:raise ValueError('STOP_INPUT impossible Jmp')
        shares[n]=j/y
    mass=total(shares.values())
    raw={n:shares[n]-(mass-shares[n])/16 for n in NAMES}
    assert total(raw.values())==0
    z={n:float(raw[n])for n in NAMES}
    nxt={n:z[NAMES[(i+1)%17]]for i,n in enumerate(NAMES)}
    return dict(ready_T=True,last_u=u,d=d,z=z,z_next=nxt,raw_sum=Q(0),
                rounded_sum=total(binary(a)for a in z.values()),
                round_error_sum=total(binary(z[n])-raw[n]for n in NAMES))
