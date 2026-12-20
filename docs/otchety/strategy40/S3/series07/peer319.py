import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day-1
    keep=set(p.base)
    valid,day,_,dow=d['schedule'][i]
    if not valid or (not day if key not in 'DEF' else day or dow!=4):
        return keep
    prices={}
    for j in range(17):
        row=np.round([d['hour_o'][i,0,j]]+[d['hour_c'][i,k,j] for k in (2,3,8)],12)
        if np.isfinite(row).all() and min(row)>0:
            prices[j]=tuple(row)
    if len(prices)<9:
        return keep
    whole={j:np.round(z/o,12) for j,(o,x,y,z) in prices.items()}
    active=[j for j in sorted(p.base) if j in prices and held[-1,j]]
    lower=sum(o>=z for o,x,y,z in prices.values())>len(prices)//2
    higher=sum(o<x for o,x,y,z in prices.values())>len(prices)//2
    for j in p.base & set(prices):
        start,mid,late,end=prices[j]
        if key in 'ADG':
            hit=j not in active and end<=start and (key=='G' or min(mid,late)>start)
        elif key in 'BEI':
            if len(active)<2 or j!=min(active,key=whole.get):
                continue
            values=whole if key=='I' else {k:np.round(z/y,12) for k,(o,x,y,z) in prices.items()}
            hit=values[j]<=np.median(list(values.values()))
        else:
            hit=j in active and lower and (end<start if key=='J' else higher and end<mid)
        if hit:
            keep.remove(j)
            trace[j]=1
    return keep
