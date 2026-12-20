import numpy as np

LIVE="ABCDEFGIJ"


def compute(d,v):
    c=d['c'].T
    out={k:np.zeros_like(d['fresh']) for k in ('ok',*LIVE)}
    for day in range(22,len(c[0])-1):
        block=c[:,day-22:day+1]
        ids=np.where((np.isfinite(block)&(block>0)).all(1)&
                     d['fresh'][day-22:day+1].all(0))[0]
        if len(ids)<9:
            continue
        r=np.round((block[ids,21:]/block[ids,:2]-1)*10**12)
        center=np.median(r,axis=0)
        spread=r.max(0)-r.min(0)
        left=center-r.min(0)
        for pos,j in enumerate(ids):
            lag=slice(day-1,day+1)
            price=d['hour_c'][lag,:,j]
            opens=d['hour_o'][lag,:,j]
            qty=v[lag,:,j]
            if not all(np.isfinite(a).all() and (a>0).all() for a in (price,opens,qty)):
                continue
            t=day+1
            out['ok'][t,j]=True
            vals=price*qty
            total=vals.sum(axis=1)
            delta=np.round(price/opens,12)
            def subset(active):
                return np.array([vals[idx,active[idx]].sum() for idx in (0,1)])
            if r[pos,1]==max(r[:,1]):
                up=subset(delta>1)
                out['D'][t,j]=spread[0]<spread[1]
                out['G'][t,j]=np.round(np.diff(up)[0]/sum(total),9)<=0
                out['A'][t,j]=out['D'][t,j] and out['G'][t,j]
            if price[0,8]<=price[1,8]:
                continue
            down=subset(delta<1)
            out['E'][t,j]=left[1]>left[0]
            out['I'][t,j]=np.round(np.diff(down)[0]/sum(total),9)>0
            out['B'][t,j]=out['E'][t,j] and out['I'][t,j]
            out['F'][t,j]=not r[pos,1]>center[1]
            y,z=np.round(down/total,9)
            out['J'][t,j]=not z<y
            out['C'][t,j]=not (not out['F'][t,j] and z<y)
    return out


def review(d,p,key,s,old,held,fills,trace):
    keep=set(p.base)
    for j in p.base:
        if bool(held[-1,j])==(key in 'ADG'):
            continue
        if d['peer_'+key][p.day,j]:
            trace[j]=1
            keep.remove(j)
    return keep
