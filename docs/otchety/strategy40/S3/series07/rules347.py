import numpy as np

LIVE = "ABCDEFGIJ"


FEE=10**9


def step(x,y):
    return int(np.rint(np.log(x/y)*1.e12))


def usual(d,i,j):
    c,o=(d['hour_'+name][i-20:i,:,j] for name in ('c','o'))
    keep=(np.isfinite(c)&np.isfinite(o)&(c>0)&(o>0)).all(1)
    if keep.sum()>=10:
        return np.median(np.abs(np.rint(np.log(c[keep]/o[keep])*1.e12)))


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    team=p.base.copy()
    paid=s.setdefault('paid',np.zeros(17,int))
    for f in fills[-9:]:
        paid[f>0]=1
        paid[(f<0)&(paid>0)]=2
    paid[~(p.base&p.prev)]=0
    if i<21:
        return team
    v=d['c'][i-21:i]
    ok=(d['fresh'][i-21:i]&np.isfinite(v)&(v>0)).all(0)
    owner=held[-1]
    pool=team&ok&d['k'][i-1]
    for j in np.flatnonzero(pool&(owner==(key in 'ADG'))):
        path=v[:,j]
        if key in 'BEI':
            distance=step(path[:-1].max(),path[-1])
            block=paid[j]==2 and (key=='I' or distance<(0 if key=='E' else FEE))
        else:
            size=usual(d,i,j)
            if size is None:
                continue
            if key in 'ADG':
                a,b=path[-6:-1].mean(),path[-5:].mean()
                if not path[-1].round(12)<b.round(12)<a.round(12):
                    continue
                loss=step(a,b)
                block={'A':max(size,loss)>=FEE,'D':loss>=size,'G':True}[key]
            else:
                lost=np.flatnonzero(owner&~team)
                if owner.sum()!=3 or len(lost)!=1 or not ok[lost[0]]:
                    continue
                u=v[:,lost[0]]
                diff=step(path[-1],path[-2])-step(u[-1],u[-2])
                block=key=='J' or diff<=size+(FEE if key=='C' else 0)
        if block:
            team[j]=False
            trace[j]=1
    return team
