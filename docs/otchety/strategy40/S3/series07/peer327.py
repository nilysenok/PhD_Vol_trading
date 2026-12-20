import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    b=d['balances'][p.day]
    keep=set(p.base)
    if (key in 'ABC' and b[0]!=1) or (key in 'DEF' and b[16]!=1):
        return keep
    prices={}
    for j in range(17):
        op,cl=np.round([d['hour_o'][t,0,j],d['hour_c'][t,8,j]],12)
        if min(op,cl)>0 and np.isfinite([op,cl]).all():
            prices[j]=op,cl
    weak={q for q,(x,y) in prices.items() if y<x}
    for j in p.base:
        if key in 'ADG':
            drop=not held[-1,j] and j in weak and (key!='A' or b[1]==b[2]==-1)
        elif key in 'BEI':
            drop=held[-1,j] and j in prices and len(prices)>=9 and len(weak)>len(prices)//2
            if drop and key=='B' and b[1]==b[2]==1:
                last=next(k for k in range(len(fills)-1,-1,-1) if fills[k,j]>0)
                price=np.round(d['hour_o'][divmod(last,9)][j],12)
                if price<prices[j][1]:
                    drop=False
        else:
            drop=(key!='C' or b[5]==1 and b[1]==b[6]==-1) and held[-1,j]
            drop=drop and j in p.first and p.x[j]<1 and d['fresh'][t-1,j] and np.round(d['hh'][t-1,j],12)==1
        if drop:
            keep.remove(j)
            trace[j]=1
    return keep
