import numpy as np

LIVE="ABCDEFGIJ"


def compute(d,v):
    c,o=d['hour_c'],d['hour_o']
    complete=((c>0)&(o>0)&(v>0)&np.isfinite(c)&np.isfinite(o)&np.isfinite(v)).all(1)
    out={k:np.zeros_like(complete) for k in ('ok',*LIVE)}
    if len(c)<=22:
        return out
    count=np.vstack((np.zeros((1,17),int),np.cumsum(complete,axis=0)))
    mask=(count[20:-3]-count[:-23]>=10)&complete[20:-2]&complete[21:-1]
    i,j=np.where(mask)
    if not len(i):
        return out
    days=i[:,None]+np.arange(20)
    t=i+22
    out['ok'][t,j]=True
    good=complete[days,j[:,None]]
    ref=np.nanmedian(np.where(good[:,:,None],v[days,:,j[:,None]],np.nan),axis=1)
    def one(a):
        high=np.round(v[a,:,j]/ref,9)>1
        up=np.round(c[a,:,j],12)>np.round(o[a,:,j],12)
        value=v[a,:,j]*c[a,:,j]
        def share(part):
            return np.round((value*part).sum(1)/value.sum(1),9)
        return ((up&high).sum(1),up.sum(1),high.sum(1),share(up),share(high),
                share(np.arange(9)>=6))
    prior,last=one(t-2),one(t-1)
    b,z=np.round(o[t-2,0,j],12),np.round(c[t-2,8,j],12)
    start,finish=np.round(o[t-1,0,j],12),np.round(c[t-1,8,j],12)
    for k,x,y in zip('ADG',prior,last):
        out[k][t,j]=(finish>start)&(y<x)
    out['B'][t,j]=(finish<z)&(last[3]<=.5)
    out['E'][t,j]=(finish<z)&(last[1]<=4)
    out['I'][t,j]=(finish<z)&(last[4]<=.5)
    bear=(start>finish)&(z>b)
    engulf=(start>=z)&(finish<=b)
    final=last[-1]>prior[-1]
    out['F'][t,j]=bear&engulf
    out['J'][t,j]=bear&final
    out['C'][t,j]=bear&engulf&final
    return out


def decide(d,p,key,s,old,held,fills,trace):
    deny=d['rule_'+key][p.day]&p.base&(held[-1] if key not in 'ADG' else ~held[-1])
    trace[deny]=1
    return p.base&~deny
