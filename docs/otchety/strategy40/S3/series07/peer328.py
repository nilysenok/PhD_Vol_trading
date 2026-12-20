import numpy as np

LIVE = "ABCDEFGIJ"


def review(d,p,key,s,old,held,fills,trace):
    t=p.day-1
    b=d['balances'][t+1]
    result=set(p.base)
    kept=b[16]==1 if key in 'GIJ' else b[0]==1
    if not kept or (key in 'CF' and b[5]!=1):
        return result
    for j in p.base:
        if key in 'ADG':
            drop=dict(A=b[4]==1 and b[3]==-1,D=b[1]==-1,G=True)[key] and not held[-1,j]
            cl,prior=np.round([d['c'][t,j],d['c'][t-1,j]],12)
            drop=drop and d['fresh'][t,j] and d['fresh'][t-1,j]
            drop=drop and np.isfinite([cl,prior]).all() and 0<cl<prior
        elif key in 'BEI':
            drop=held[-1,j] and j in p.first and (key=='I' or b[1]==-1)
            if drop and key=='B' and p.first.index(j)==0 and b[3]==1:
                drop=False
        else:
            opposite=lambda x,y:x!=0 and x==-y
            active=dict(C=opposite(b[4],b[8]),F=opposite(b[1],b[6]),J=True)[key]
            drop=active and held[-1,j] and len(p.price)>=9 and j in p.y
            if drop:
                center=np.median([p.x[k] for k in p.price])
                drop=p.x[j]<center and p.y[j]<1.
        if drop:
            result.remove(j)
            trace[j]=1
    return result
