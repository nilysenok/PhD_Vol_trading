import numpy as np

LIVE="ABCDEFGIJ"


def compute(d,v):
    daily=d['c']
    o,c=d['hour_o'],d['hour_c']
    present=d['fresh']&np.isfinite(daily)&(daily>0)
    full=np.logical_and.reduce([np.isfinite(x)&(x>0) for x in (v,o,c)]).all(1)
    out={k:np.zeros_like(present) for k in ('ok',*LIVE)}
    for t in range(23,len(daily)):
        pool=present[t-23:t].all(0)
        if pool.sum()<9:
            continue
        prices=daily[t-23:t,pool]
        x=np.rint((prices[-2:]/prices[:2]-1)*1.e12).astype(np.int64)
        med=np.median(x,axis=1)
        low=med-x.min(1)
        wider=np.ptp(x,axis=1)
        use=full[t-2:t,pool].all(0)
        if not use.any():
            continue
        j=np.flatnonzero(pool)[use]
        out['ok'][t,j]=True
        p=c[t-2:t,:,j]
        op=o[t-2:t,:,j]
        money=p*v[t-2:t,:,j]
        move=(p/op).round(12)
        total=money.sum(1)
        good=(money*(move>1)).sum(1)
        bad=(money*(move<1)).sum(1)
        def growth(values):
            return ((values[1]-values[0])/total.sum(0)).round(9)>0
        lead=x[1,use]==x[1].max()
        drop=p[1,-1]<p[0,-1]
        share=(bad/total).round(9)
        choices=[('ADG',lead,wider[1]>wider[0],~growth(good)),
                 ('BEI',drop,low[1]>low[0],growth(bad)),
                 ('CFJ',drop,x[1,use]<=med[1],share[1]>=share[0])]
        for (k,a,b),base,u,w in choices:
            out[a][t,j]=base&u
            out[b][t,j]=base&w
            out[k][t,j]=base&((u|w) if k=='C' else (u&w))
    return out


def decide(d,p,key,s,old,held,fills,trace):
    deny=d['rule_'+key][p.day]&p.base&(held[-1] if key not in 'ADG' else ~held[-1])
    trace[deny]=1
    return p.base&~deny
