import numpy as np

LIVE = "ABCDEFGIJ"


def block(c,m,k):
    log=[int(x) for x in np.round(np.log(c[1:]/c[:-1])*10**12)]
    no_growth=sum(log[:-63])<=0
    fall=sum(log[-63:-21])<0
    daily=np.round(c[1:]/c[:-1]-1,12)
    if k in 'CFJ':
        if daily[-1]>=0:
            return False
        days=daily[-21:][m[-21:]<0]
        if len(days)<4:
            return False
    else:
        days=daily[-63:][m<0]
        if len(days)<12:
            return False
    balance=np.count_nonzero(days>0)<=np.count_nonzero(days<0)
    if k in 'ABDEGI':
        first=fall if k in 'BEI' else no_growth
        second=np.round(days.sum(),12)<=0 if k in 'BEI' else balance
        return (first or k in 'GI') and (second or k in 'DE')
    return (no_growth and k!='J') or (balance and k!='F')


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    i=p.day
    if i<253:
        return keep
    z=d['c'][i-253:i].T
    good=np.isfinite(z)&(z>0)&d['fresh'][i-253:i].T
    group=np.where(good[:,-64:].all(1))[0]
    for j in p.base:
        if len(group)<9 or not good[j].all() or bool(held[-1,j])!=(key in 'CFJ'):
            continue
        prices=z[group[group!=j],-64:]
        changes=np.round(prices[:,1:]/prices[:,:-1]-1,12)
        m=np.round(np.median(changes,axis=0),12)
        if block(z[j],m,key):
            trace[j]=1
            keep.remove(j)
    return keep
