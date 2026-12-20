import numpy as np

LIVE = "ABCDEFGIJ"


def observations(d,i):
    data = {}
    for j in np.flatnonzero(d['fresh'][i-1]&d['fresh'][i-2]):
        data[j] = np.log(d['c'][i-1,j]/d['c'][i-2,j])
    return data if len(data)>=9 else {}


def slope(rows):
    if len(rows)<32:
        return None
    factor,price = np.array(rows).T
    center = factor-factor.mean()
    square = np.dot(center,center)
    if square<=1e-12:
        return None
    return np.round(np.dot(center,price-price.mean())/square,10)


def review(d,p,key,s,old,held,fills,trace):
    i=p.day
    fresh = d['fx'][i,0]==1
    rates=observations(d,i)
    if not rates:
        return set(p.base)
    market = np.median(list(rates.values()))
    factor = d['fx'][i,2] if key in 'ABC' else market
    for j,y in rates.items():
        tail=s.setdefault(j,[])
        if fresh:
            tail.append((i,factor,y))
    keep=set(p.base)
    if not fresh and key in 'ABC':
        return keep
    for j in keep.copy() & set(rates):
        y = np.round(rates[j],10)
        if key in 'ADG':
            match = not held[-1,j] and y>0
        elif key in 'BEI':
            match = bool(held[-1,j]) and y<0
        else:
            match = y<=np.round(market,10)
        if not match:
            continue
        if key not in 'GIJ':
            load=slope([(x,v) for day,x,v in reversed(s[j]) if i-63<=day<i])
            if load is None:
                continue
            if key in 'CF':
                prior=slope([(x,v) for day,x,v in s[j] if i-126<=day<i-63])
                if prior is None or np.sign(prior)*np.sign(load)!=-1:
                    continue
            elif np.round(np.round(factor,10)*load,10)<y:
                continue
        keep.remove(j)
        trace[j]=1
    return keep
