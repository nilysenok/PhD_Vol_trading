import numpy as np

LIVE = "ABCDEFGIJ"


def flags(d,i,j):
    if i<255:
        return set()
    a=d['c'][i-255:i]
    valid=d['fresh'][i-255:i]&np.isfinite(a)&(a>0)
    if not valid[:,j].all():
        return set()
    loc=np.r_[0:3,231:234,252:255]
    market=valid[loc].all(0)
    market[j]=False
    if market.sum()<8:
        return set()
    idx=np.r_[j,np.flatnonzero(market)]
    changes=np.array([a[-3:,idx]/a[-3-len_:len(a)-len_,idx]-1 for len_ in (252,21)]).round(12)
    own=changes[:,:,0]
    med=np.median(changes[:,:,1:],axis=-1).round(12)
    avg=changes[:,:,1:].mean(-1).round(12)
    c=np.round(a[:,j],12)
    first=d['k'][i-1,j] and not d['k'][i-2,j] and c[-1]<=c[-2]
    breakout=c[-1]>c[-22:-1].max() and c[-2]<=c[-23:-2].max()
    catch=own[1,-1]>med[1,-1] and c[-1]<=c[:-1].max()
    def drop(y,m,repeat=False):
        return first and min(y[-2:])>0 and m[-1]<0 and ((m[-2]<0)==repeat)
    def pause(y,m,repeat=False):
        return breakout and max(y[-2:])<0 and not (m[-1]>0 and ((m[-2]>0)==repeat))
    def split(y,m,repeat=False):
        diff=y*m<0
        return catch and diff[1:].all() and diff[0]==repeat
    go=dict(A=drop(*avg),D=drop(*own),G=drop(*avg,True),
            B=pause(*med),E=pause(*own),I=pause(*med,True),
            C=split(*med),F=split(*own),J=split(*med,True))
    return {k for k,v in go.items() if v}


def decide(d,p,key,s,old,held,fills,trace):
    keep=p.base.copy()
    for j in np.flatnonzero(keep&~held[-1]):
        if key in flags(d,p.day,j):
            keep[j]=False
            trace[j]=1
    return keep
