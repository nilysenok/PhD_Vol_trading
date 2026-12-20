import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    keep=set(p.base)
    def breadth(t):
        return list(d['metals'][t,10:14]).count(1)>2
    if not d['metals'][i,0] or not d['metals'][i-1,0]:
        return keep
    previous,today=breadth(i-1),breadth(i)
    length=6 if key in 'ADG' else 7 if key in 'BEI' else 3
    prices={j:np.round(d['c'][i-length:i,j],12)
            for j in range(17) if all(d['fresh'][i-length:i,j])}
    if length==3:
        if len(prices)<9:
            return keep
        def positive(t):
            return sum(v[t]>v[t-1] for v in prices.values())>len(prices)//2
        turn=positive(2) and not positive(1)
    for j in p.base & set(prices):
        q=prices[j]
        if bool(held[-1,j])!=(length==7):
            continue
        if length==6:
            movement=all(z<q[-1] for z in q[:5])
            regime=previous and not today
        elif length==7:
            if q[-1]>=q[-2]:
                continue
            movement=all(z<q[-2] for z in q[:5])
            regime=not (today and not previous)
        else:
            movement=turn
            regime=previous and today
        if (key in 'GIJ' or movement) and (key in 'DEF' or regime):
            trace[j]=1
            keep.remove(j)
    return keep
