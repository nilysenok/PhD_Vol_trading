import numpy as np

LIVE = "ABCDEFGIJ"


def weaker(d,i,j,group):
    from rules330 import value
    c=d['c'][i-131:i:5]
    ok=(d['fresh'][i-131:i:5]&np.isfinite(c)&(c>0)).all(0)
    if ok.sum()<9 or not ok[j] or not ok[group].all():
        return
    r=np.zeros((26,17))
    r[:,ok]=(c[1:,ok]/c[:-1,ok]-1).round(12)
    factor=np.median(r[:,ok],axis=1)
    if factor.std()<=1.e-9:
        return
    x=factor-factor.mean()
    y=r-r.mean(0)
    resid=(y-x[:,None]*np.round(x@y/(x@x),9)).round(12)
    other=np.flatnonzero(ok&~np.isin(np.arange(17),[j,*group]))
    def links(which):
        return [value(resid[:,j],resid[:,q]) for q in which]
    a,b=links(group),links(other)
    if None not in a+b:
        return np.round(np.mean(a),9)<np.round(np.mean(b),9)


def check_rule(d,i,key,j,group):
    from rules330 import choices
    if i<131 or not len(group):
        return False
    x=d['c'][i-64:i,j]
    if not (d['fresh'][i-64:i,j]&np.isfinite(x)&(x>0)).all():
        return False
    mean=x[:-1].mean()
    hot=(x[-1]/mean).round(12)>np.round(1+np.abs(x[:-1]-mean).mean()/mean,12)
    if key in 'ADG':
        flags=choices(d,i,j,group)
        return 'G' in flags and (hot or key=='G') and ('A' in flags or key=='D')
    cols=np.r_[j,group]
    c=d['c'][i-2:i,cols]
    if not (d['fresh'][i-2:i,cols]&np.isfinite(c)&(c>0)).all():
        return False
    moves=(c[1]/c[0]-1).round(12)
    if key in 'BEI':
        if np.round(np.median(moves),12)<=0:
            return False
        less=weaker(d,i,j,group)
        return less is not None and not ((less or key=='E') and (moves[0]>0 or key=='I'))
    if moves[0]>=0 or moves[1:].mean().round(12)>=0:
        return False
    flags=choices(d,i,j,group)
    return 'J' in flags and (hot or key=='J') and ('C' in flags or key=='F')


def decide(d,p,key,s,old,held,fills,trace):
    keep=p.base.copy()
    owners=held[-1]&p.base
    for j in np.flatnonzero(p.base&(held[-1]==(key not in 'ADG'))):
        neighbors=np.flatnonzero(owners&(np.arange(17)!=j))
        if check_rule(d,p.day,key,j,neighbors):
            trace[j]=1
            keep[j]=False
    return keep
