import numpy as np

LIVE = "ABCDEFGIJ"


from interruption6 import apply


def decide(d,p,key,s,old,held,fills,trace):
    p.raw=key
    group='ABCABCABC'[LIVE.index(key)]
    return apply(d,p,group,s,old,held,fills,trace,entry,recover)


def pair(d,i,j):
    a=d['hour_o'][i,0,j]
    b=d['hour_c'][i,8,j]
    if np.isfinite(a+b) and min(a,b)>0:
        return a,b


def entry(d,p,key,j,buy,held,fills):
    i=p.day
    if i<253 or buy//9>=i-1:
        return
    c=d['c'][i-253:i,j]
    if not (d['fresh'][i-253:i,j]&np.isfinite(c)&(c>0)).all():
        return
    previous=pair(d,i-2,j)
    last=pair(d,i-1,j)
    if not previous or not last:
        return
    start,finish=last
    ordered=np.round([previous[1],start,finish],12)
    if not (ordered[0]>ordered[1]>ordered[2]):
        return
    path=np.rint(np.log(c[1:]/c[:-1])*1.e12).astype(np.int64)
    senior=path[:189].sum()>0
    if key=='A':
        return senior,ordered[2]
    if key=='B':
        middle=(path[189:231].reshape(2,21).sum(1)>0).all()
        fast=c[-1].round(12)>c[-6].round(12)
        if (p.raw=='I' or middle) and (p.raw=='E' or fast):
            return
    else:
        bigger=np.rint(np.log(start/finish)*1.e12)>np.rint(np.log(previous[1]/start)*1.e12)
        if (senior and p.raw!='J') or (not bigger and p.raw!='F'):
            return
    return True


def recover(d,p,key,j,sale,level):
    if key!='A':
        return True
    senior,mark=level
    last=pair(d,p.day-1,j)
    return (p.raw=='G' or senior) and (p.raw=='D' or
          (last is not None and last[1].round(12)>max(mark,last[0].round(12))))
