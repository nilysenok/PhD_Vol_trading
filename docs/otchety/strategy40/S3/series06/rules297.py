import numpy as np
from interruption6 import apply

LIVE = 'ABCDEFGIJ'


def decide(d,p,key,s,old,held,fills,trace):
    return apply(d,p,key,s,old,held,fills,trace,entry,recover)


def mask(d,t,i,j):
    op=d['hour_o'][t:i+1,:,j]
    cp=d['hour_c'][t:i+1,:,j]
    return np.isfinite(op+cp)&(op>0)&(cp>0)


def entry(d,p,key,j,buy,held,fills):
    i=p.day-1
    t,h=divmod(buy,9)
    own=mask(d,t,i,j)
    if key=='B':
        ix=np.flatnonzero(own)+t*9
        ix=ix[ix>=buy]
        back=np.flatnonzero((np.diff(ix)>1)&(ix[1:]>=9*i))
        op=d['hour_o'].reshape(-1,17)[:,j]
        cp=d['hour_c'].reshape(-1,17)[:,j]
        if len(back) and ((op[ix[back+1]].round(12)<op[buy].round(12))&
                         (cp[ix[back]].round(12)>op[buy].round(12))).any():
            return buy
        return None
    if i<=t or not 0<own[-1].sum()<9:
        return None
    ix=np.flatnonzero(own[-1])
    final=d['hour_c'][i,ix[-1],j].round(12)
    if key=='A':
        n=own[1:-1].sum(1)
        if ((n>0)&(n<9)).any():
            return None
        gap=i*9+np.flatnonzero(~own[-1])[0]
        before=np.flatnonzero(own)+9*t
        back=before[(before<gap)&(before>=buy)][-1]
        if i*9+ix[-1]>gap and final<d['hour_c'][back//9,back%9,j].round(12):
            return [j]
    elif final<d['hour_o'][i,ix[0],j].round(12):
        group=np.flatnonzero(held[-1])
        if len(group)==3 and all(mask(d,i,i,k).all() for k in group if j!=k):
            return group


def recover(d,p,key,j,sale,level):
    i=p.day-1
    if key=='B':
        t=level//9
        ix=np.flatnonzero(mask(d,t,i,j))+9*t
        c=d['hour_c'].reshape(-1,17)[:,j]
        before=ix[(ix>=level)&(ix<sale)]
        after=ix[ix>=sale]
        return len(after)>0 and c[after].max().round(12)>c[before].max().round(12)
    return sale<=9*i and all(mask(d,i,i,z).all() and
            d['hour_c'][i,8,z].round(12)>d['hour_o'][i,0,z].round(12) for z in level)
