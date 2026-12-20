import numpy as np

LIVE = "ABCDEFGIJ"


def fit(x,y,beta=False):
    x,y=np.asarray(x),np.asarray(y)
    if np.std(x)<=1e-9 or (not beta and np.std(y)<=1e-9):
        return None
    cov=np.mean((x-np.mean(x))*(y-np.mean(y)))
    return np.round(cov/(np.var(x) if beta else np.std(x)*np.std(y)),9)


def check_one(d,t,j,active,key):
    if not active or t<131:
        return False
    days=np.arange(t-1,t-132,-5)[::-1]
    pool={m:d['c'][days,m] for m in range(17) if d['fresh'][days,m].all()
          and np.isfinite(d['c'][days,m]).all() and min(d['c'][days,m])>0}
    if len(pool)<9 or not active|{j}<=pool.keys():
        return False
    returns={m:np.round(q[1:]/q[:-1]-1,12) for m,q in pool.items()}
    f=np.median(list(returns.values()),axis=0)
    if np.std(f)<=1.e-9:
        return False
    beta={m:fit(f,q,True) for m,q in returns.items()}
    residual={m:np.round(q-np.mean(q)-b*(f-np.mean(f)),12)
              for m,b in beta.items() for q in (returns[m],)}
    if key in 'ADGBEI':
        links=[fit(residual[j],residual[m]) for m in active]
        if None in links:
            return False
        if key in 'ADG':
            others=set(pool)-active-{j}
            peers=[fit(residual[j],residual[m]) for m in others]
            if None in peers:
                return False
            if key=='G':
                return True
            if key=='D':
                return beta[j]>0 and beta[j]>np.median([beta[m] for m in others])
            with_owners=np.round(sum(links)/len(links),9)
            return with_owners>0 and with_owners>np.round(sum(peers)/len(peers),9)
        growth=lambda m:np.round(pool[m][-1]/pool[m][0],12)
        if len(active)!=2 or any(growth(m)<=growth(j) for m in active):
            return False
        if key=='E':
            return all(beta[m]<beta[j] for m in active)
        return key=='I' or links[0]>abs(links[1]) or links[1]>abs(links[0])
    basket=lambda x:np.round(sum(x[m] for m in active)/len(active),12)
    weeks=basket(returns)
    e=basket(residual)
    changes=[]
    for group in (weeks<0,weeks>=0):
        c,b=[],[]
        for sl in (slice(13),slice(13,None)):
            mask=group[sl]
            if mask.sum()<4:
                return False
            c.append(fit(residual[j][sl][mask],e[sl][mask]))
            b.append(fit(f[sl][mask],returns[j][sl][mask],True))
        if None in c or (key=='F' and None in b):
            return False
        prior,current=b if key=='F' else c
        changes.append((current>prior,current>0))
    return key=='J' or all(changes[0]) and not changes[1][0]


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    occupied=keep.intersection(np.flatnonzero(held[-1]))
    for j in p.base-occupied:
        if check_one(d,p.day,j,occupied,key):
            keep.remove(j)
            trace[j]=1
    return keep
