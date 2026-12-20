import numpy as np

LIVE = "ABCDEFGIJ"


def decide(d,p,key,s,old,held,fills,trace):
    i=p.day
    t=i-1
    live,l,r,_,_,_,month,day=d['index_notice'][i,:8]
    gate=(month in (3,6,9,12) and day in range(1,16)) if key in 'DEF' else live
    if not gate:
        s.clear()
        return p.base.copy()
    f=s.setdefault('initial',i)
    if t<=f or (key in 'ABC' and l+r==0) or (key=='B' and min(l,r)==0):
        return p.base.copy()
    op=d['hour_o'][f,0].round(12)
    path=d['hour_c'][f:i,8].round(12)
    def observed(v):
        return np.isfinite(v)&(v>0)
    pool=observed(op)&observed(path[-1])
    if key in 'ADG':
        cut=~held[-1]&(path[0]>op)&observed(path).all(0)&(np.diff(path,axis=0)<=0).all(0)
    elif key in 'BEI':
        y=d['hour_o'][t,0].round(12)
        pool&=observed(y)&observed(path[0])
        count=pool.sum()
        turn=count>=9 and (path[0, pool]>op[pool]).sum()*2>count and (path[-1,pool]<y[pool]).sum()*2>count
        cut=held[-1]&turn
    else:
        if pool.sum()<9:
            return p.base.copy()
        q=np.divide(path[-1],op,out=np.zeros(17),where=pool).round(12)
        balance=(q[pool]>1).sum()-(q[pool]<1).sum()
        if key=='C' and balance*(l-r)<0:
            return p.base.copy()
        cut=held[-1]&(q<np.median(q[pool]))
    trace[pool&cut&p.base]=1
    return p.base&~(pool&cut)
