import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    former=s.get('former',-1)
    s['former']=-1 if p.lead is None else int(p.lead)
    pool={j for j in range(17) if all(d['fresh'][i-3:i,j])}
    rights=set(p.base)
    if len(pool)<9:
        return rights
    def move(t):
        values={j:np.round(d['c'][t,j]/d['c'][t-1,j],12) for j in pool}
        order=sorted(values.values())
        n=len(order)
        return values,(order[(n-1)//2]+order[n//2])/2,order[(n-1)//2]>1
    a,m,broad=move(i-2)
    b,w,later=move(i-1)
    pair=tuple(int(d['fx'][t,1]) if d['fx'][t,0] else None for t in (i-1,i))
    for j in p.base & pool:
        if key in 'ADG':
            if not held[-1,j]:
                continue
            price = not broad and later and a[j]>1 and b[j]<=w
            currency = pair==(1,1)
        elif key in 'BEI':
            if held[-1,j]:
                continue
            price = broad and later and a[j]<=1 and b[j]>w
            currency = pair==(1,-1)
        else:
            if a[j]>=m or b[j]>=w:
                continue
            price = former in pool and a[former]>m and b[former]<=w
            currency = pair in ((1,-1),(-1,1))
        if (key in 'GIJ' or price) and (key in 'DEF' or currency):
            rights.remove(j)
            trace[j]=1
    return rights
