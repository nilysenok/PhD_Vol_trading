import numpy as np

LIVE = "ABCDEFGIJ"


def flags(c,market):
    r=np.rint(np.log(c[1:]/c[:-1])*1.e12).astype(np.int64)
    old=r[:189].sum()<=0
    middle=r[189:231].sum()<0
    x=(c[-63:]/c[-64:-1]-1).round(12)
    red=market<0
    local=red[-21:]
    weak=np.sign(x[red]).sum()<=0
    poor=x[red].sum().round(12)<=0
    last=np.sign(x[-21:][local]).sum()<=0
    pick=dict(A=old and weak,D=old,G=weak,B=middle and poor,E=middle,I=poor,
              C=old or last,F=old,J=last)
    return {key for key,v in pick.items() if v and (
        (x[-1]<0 and local.sum()>=4) if key in 'CFJ' else red.sum()>=12)}


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    if i<253:
        return team
    px=d['c'][i-253:i]
    valid=d['fresh'][i-253:i]&np.isfinite(px)&(px>0)
    market=valid[-64:].all(0)
    if market.sum()<9:
        return team
    for j in np.flatnonzero(team&valid.all(0)&(held[-1]==(key in 'CFJ'))):
        mask=market.copy()
        mask[j]=False
        m=px[-64:,mask]
        changes=(m[1:]/m[:-1]-1).round(12)
        if key in flags(px[:,j],np.median(changes,axis=1).round(12)):
            team[j]=False
            trace[j]=1
    return team
