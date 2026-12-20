"""Independent daily histories via indexed rolling windows."""
import numpy as np
import pandas as pd
from check_signals import robust


def old_median(x):
    out=np.full_like(x,np.nan)
    for j in range(x.shape[1]):
        values=pd.Series(x[:,j]).dropna()
        median=values.rolling(60).median()
        age=pd.Series(values.index,index=values.index).shift(59)
        at=median.reindex(range(len(x))).ffill().shift()
        stamp=age.reindex(range(len(x))).ffill().shift()
        out[:,j]=at.where(stamp>=np.arange(len(x))-120)
    return out


def history(p,k=51):
    stock=pd.DataFrame(p.close[:,:,k])
    market=pd.Series(p.market[:,k,3])
    x=np.log(stock/stock.shift()).to_numpy()
    r=x-np.log(market/market.shift()).to_numpy()[:,None]
    l=np.log(stock.div(market,axis=0))
    h=l.shift().rolling(50)
    dev=h.std().to_numpy()
    dist=(l-h.mean()).to_numpy()
    a,b=robust(x),robust(r)
    ok=(a>0)&(b>0)&(dev>0)&np.isfinite(x+r+dist)
    return dict(A=ok&(x<0)&(x<old_median(x)-2*a),B=ok&(r<0)&(r<old_median(r)-2*b),
                C=ok&(dist < -2.5*dev),D=ok)


def verify98(p,sig):
    for k,v in history(p).items():
        for attr in ('signal','accept'):
            assert np.array_equal(v[p.first-1:-1],sig[k+attr])
        assert np.allclose(p.close[p.first-1:-1,:,51],sig[k+'reference'],equal_nan=True)


def verify99(p,sig):
    low=history(p)['C'][p.first-1:-1]
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(low,sig[k+attr])


def verify100(p,sig):
    verify99(p,sig)


def verify101(p,sig):
    raw=history(p)['B']
    x=np.full_like(p.close[:,:,51],np.nan)
    stock=p.close[:,:,51]
    x[1:]=np.log(stock[1:]/stock[:-1])
    s=robust(x)
    change=np.r_[np.nan,np.diff(p.market[:,51,3])][:,None]
    for k,test in zip('ABCD',[(2*x < -s)&(change>=0),(2*x < -s)&(change<0),
                              (abs(2*x)<=s)&(change>0),raw]):
        assert np.array_equal(raw[p.first-1:-1],sig[k+'signal'])
        assert np.array_equal((test&raw)[p.first-1:-1],sig[k+'accept'])


def verify102(p,sig):
    raw=history(p)
    d,ok=raw['C'],raw['D']
    x=p.close[:,:,51]
    index=p.market[:,51,3]
    change=np.full_like(x,np.nan)
    change[1:]=np.log(x[1:]/x[:-1])-np.log(index[1:]/index[:-1])[:,None]
    masks={k:np.zeros_like(d) for k in 'ABCD'}
    for i,j in zip(*np.nonzero(d)):
        if not ok[i-1,j]:
            continue
        masks['D'][i,j]=True
        t=i
        while t>0 and d[t-1,j]:
            t-=1
        if t==i:
            masks['A'][i,j]=True
            masks['B'][i,j]=ok[i-10:i,j].all() and d[i-10:i,j].any()
        elif ok[t-1,j] and change[i,j]>0 and not (change[t+1:i,j]>0).any():
            masks['C'][i,j]=True
    for k,v in masks.items():
        assert np.array_equal(masks['D'][p.first-1:-1],sig[k+'signal'])
        assert np.array_equal(v[p.first-1:-1],sig[k+'accept'])


def verify103(p,sig):
    anchors=dict(A=p.close[:,:,51],B=np.sort(p.close[:,:,46:52],axis=2)[:,:,2:4].mean(2),
                 D=p.close[:,:,53])
    anchors['B'][~np.isfinite(p.close[:,:,46:52]).all(2)]=np.nan
    low={}
    val={}
    ok=np.ones_like(anchors['A'],bool)
    for k,v in anchors.items():
        f=np.log(pd.DataFrame(v).div(p.market[:,51,3],axis=0))
        w=f.shift().rolling(50)
        ok&=(w.std().to_numpy()>0)&np.isfinite(v)&np.isfinite(f.to_numpy())
        low[k]=(w.mean()-w.std()*2.5).to_numpy()
        val[k]=f.to_numpy()
    masks={k:ok&(v<low[k]) for k,v in val.items()}
    masks['C']=masks['D']&(low['D']<=val['A'])
    for k,w in masks.items():
        for attr in ('signal','accept'):
            assert np.array_equal(w[p.first-1:-1],sig[k+attr])


def verify104(p,sig):
    raw=history(p)['C']
    x=p.close[:,:,51]
    m=p.market[:,51,3]
    for k in 'ABCD':
        assert not (sig[k+'signal']&~raw[p.first-1:-1]).any()
        assert not (sig[k+'accept']&~sig[k+'signal']).any()
    for i,j in zip(*np.nonzero(raw)):
        if i<p.first-1 or i==len(raw)-1:
            continue
        h=[]
        ok=True
        for v in (x[:,j],m):
            t=v[max(0,i-220):i]
            h.append(t[np.isfinite(t)][-200:])
            ok &= len(h[-1])==200 and np.isfinite(v[i-np.array([1,5,21])]).all()
        d=i-p.first+1
        for k in 'ABCD':
            assert sig[k+'signal'][d,j]==ok
        if ok:
            tests=(x[i,j]>h[0].mean(),m[i]>max(h[1].mean(),m[i-5]),x[i-1,j]>x[i-21,j],True)
            assert all(sig[k+'accept'][d,j]==w for k,w in zip('ABCD',tests))


def verify105(p,sig):
    from k12dev import NAMES
    names=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    stock=pd.DataFrame(p.close[:,:,51],columns=NAMES)
    x=np.log(stock/stock.shift())
    groups=np.array([x[s.split()].median(axis=1,skipna=False) for s in names]).T
    raw=history(p)['A']
    masks={k:np.zeros_like(raw) for k in 'ABCD'}
    for i,j in zip(*np.nonzero(raw)):
        ratios=[]
        for t in (1,46):
            h=slice(i-40,i+1)
            w=slice(t,t+6)
            y=(p.low[h,j,w]*p.volume[h,j,w]).sum(1)
            y[~p.present[h,j,w].all(1)]=np.nan
            past=y[:-1][np.isfinite(y[:-1])]
            ratios.append(y[-1]/np.median(past[-20:]) if len(past)>=20 else np.nan)
        u,v=ratios
        high,late,last=p.close[i,j,[6,45,51]]
        if not np.isfinite(u+v+high+late+last+groups[i].sum()):
            continue
        masks['D'][i,j]=True
        masks['A'][i,j]=v>1 and last<late
        masks['B'][i,j]=high<p.close[i-1,j,51] and v<u
        masks['C'][i,j]=.5<=v<=1.5 and sum(groups[i]<0)>=3
    for k,m in masks.items():
        assert np.array_equal(masks['D'][p.first-1:-1],sig[k+'signal'])
        assert np.array_equal(m[p.first-1:-1],sig[k+'accept'])


def verify106(p,sig):
    raw=history(p)['A']
    masks={k:np.zeros_like(raw) for k in 'ABCD'}
    for i,j in zip(*np.nonzero(raw[:-1])):
        g=p.close[i+1,:,0]
        c=p.close[i,:,51]
        use=[t for t in range(17) if t!=j and np.isfinite(g[t]+c[t])]
        if not np.isfinite(g[j]+c[j]) or len(use)<10:
            continue
        masks['D'][i,j]=True
        masks['A'][i,j]=g[j]**2<c[j]*p.close[i-1,j,51]
        masks['B'][i,j]=g[j]<c[j]
        masks['C'][i,j]=sum(g[t]<c[t] for t in use)/len(use)<2/3
    for k,m in masks.items():
        assert np.array_equal(masks['D'][p.first-1:-1],sig[k+'signal'])
        assert np.array_equal(m[p.first-1:-1],sig[k+'accept'])


def verify107(p,sig):
    raw=history(p)['C']
    l=np.log(pd.DataFrame(p.close[:,:,51]).div(p.market[:,51,3],axis=0))
    h=l.shift(2).rolling(50)
    cutoff=(h.mean()-h.std()*2.5).to_numpy()
    p.hold=np.zeros_like(raw)
    p.calm=np.zeros_like(raw)
    for j in range(17):
        skip=-1
        for t in np.flatnonzero(raw[p.first-1:-2,j])+p.first:
            if skip==t:
                continue
            p.hold[t,j]=True
            skip=t+1
            p.calm[t,j]=np.log(p.close[t,j,41]/p.market[t,41,3])<cutoff[t,j]
    for k in 'ABCD':
        event=p.hold.copy()
        if k=='C':
            event[1:] |= p.hold[:-1]
            assert np.array_equal(p.hold[p.first:],sig['Canchor'])
        for attr in ('signal','accept'):
            assert np.array_equal(event[p.first:],sig[k+attr])


def verify108(p,sig):
    raw=history(p)
    l=np.log(pd.DataFrame(p.close[:,:,51]).div(p.market[:,51,3],axis=0))
    h=l.shift(2).rolling(50)
    cutoff=(h.mean()-h.std()*2.5).to_numpy()
    p.hold=np.zeros_like(raw['C'])
    p.hold[2:-1]=raw['C'][1:-2]&~raw['C'][:-3]&raw['D'][:-3]
    p.atband=np.zeros_like(p.hold,dtype=int)
    p.atstock=p.atband.copy()
    for i,j in zip(*np.nonzero(p.hold)):
        for t in range(3,42):
            if not p.atband[i,j] and p.close[i,j,t]>=np.exp(cutoff[i,j])*p.market[i,t,3]:
                p.atband[i,j]=t+1
            if not p.atstock[i,j] and p.close[i,j,t]>=p.close[i-2,j,51]:
                p.atstock[i,j]=t+1
    for k in 'ABCD':
        event=p.hold.copy()
        ok=event.copy()
        if k=='C':
            event[1:] |= p.hold[:-1]
            ok[1:] |= p.hold[:-1]&raw['C'][:-1]
            assert np.array_equal(p.hold[p.first:],sig['Canchor'])
        assert np.array_equal(event[p.first:],sig[k+'signal'])
        assert np.array_equal(ok[p.first:],sig[k+'accept'])


def verify109(p,sig):
    verify99(p,sig)
    x=np.log(p.close[:,:,11]/p.open[:,:,1])
    flag=(x < -robust(x))&(robust(x)>0)
    for k in 'ABC':
        assert np.array_equal(flag[p.first:],sig[k+'anchor'])


def parts109(p,sig,b,cfg,ceiling,parts,oracle,books):
    first,second=parts
    assert np.array_equal(books['A'],first)
    for field in ('day','j','buy','debit','q','o','limit'):
        assert np.array_equal(first[field],books['B'][field])
    entered=np.zeros_like(sig['Csignal'])
    entered[first['day'],first['j']]=first['q']>0
    sig2=dict(sig,Caccept=entered&(sig['Canchor']==1))
    u=oracle(p,sig,'C',first,cfg,ceiling//2,(1,25,'target','past'))
    v=oracle(p,sig2,'C',second,cfg,ceiling//2,(13,25,'target','past'))
    for field in ('q','debit','credit','fee','net','gross'):
        assert np.array_equal(first[field]+second[field],b[field])
    x=b[b['q']>0]
    assert np.array_equal(x['over_out'],x['q']*100>p.volume[x['day']+p.first,x['j'],x['sell']]*cfg.participation)
    assert np.all(b['debit']+np.ceil(.0005*b['debit']+1)<=ceiling[b['day'],b['j']])
    return u[0]+v[0],u[1]+v[1],u[2]|v[2]


def verify110(p,sig):
    from rules65 import read
    from k12dev import NAMES
    events=read()
    raw=history(p)['A']
    p.hold=np.zeros_like(raw)
    p.calm=np.zeros_like(raw)
    for j,key in enumerate(NAMES):
        used=-2
        dates=list(events.loc[events.ticker==key,'record_date'])
        for d in np.flatnonzero(raw[p.first-1:-2,j])+p.first:
            if d-used>1:
                used=d
                p.hold[d,j]=True
                p.calm[d,j]=not any(344<=(p.calendar[d]-t).days<=386 for t in dates)
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(p.hold[p.first:],sig[k+attr])


def verify111(p,sig):
    cs=p.close[:,:,1:52]
    n=np.isfinite(cs).sum(2)
    mean=np.nansum(cs,axis=2)/n.clip(min=1)
    mean[n<45]=np.nan
    inputs=dict(A=p.close[:,:,51],B=mean,D=p.close[:,:,53])
    ok=np.isfinite(p.close[:,:,45])
    targets={}
    for key,v in inputs.items():
        x=np.log(p.close[1:,:,0]/v[:-1])
        s=robust(x)
        ok[:-1]&=np.isfinite(x)&(s>0)
        targets[key]=x < -2*s
    targets['C']=targets['A']&(inputs['A'][:-1]>=p.close[:-1,:,45])
    for key,v in targets.items():
        for attr in ('signal','accept'):
            assert np.array_equal((v&ok[:-1])[p.first-1:],sig[key+attr])


def verify112(p,sig):
    ref=pd.DataFrame(p.close[:,:,51]).shift()
    x=np.log(ref/ref.shift()).to_numpy()
    g=np.log(p.close[:,:,0]/ref.to_numpy())
    high=np.fmax.reduce(p.high[:,:,1:52],axis=2)
    low=np.fmin.reduce(p.low[:,:,1:52],axis=2)
    ranges=np.log(high/low)
    ranges[np.isfinite(p.close[:,:,1:52]).sum(2)<45]=np.nan
    w=pd.DataFrame(ranges).shift().to_numpy()
    a,b=robust(x),robust(g)
    ok=(a>0)&(b>0)&(w>0)&(g<0)
    for k,t in zip('ABCD',[g<old_median(x)-2*a,g<old_median(g)-2*b,g+w<0,g<-.01]):
        for key in ('signal','accept'):
            assert np.array_equal((ok&t)[p.first:],sig[k+key])


def verify113(p,sig):
    from k12dev import NAMES
    names=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    h=pd.DataFrame(p.close[:,:,51],columns=NAMES)
    x=np.log(pd.DataFrame(p.close[:,:,0],columns=NAMES)/h.shift())
    a=x.copy()
    b=x*np.nan
    i=pd.Series(p.market[:,1,3])/pd.Series(p.market[:,51,3]).shift()
    for t in NAMES:
        rest=x.drop(columns=t)
        a[t]=x[t]-rest.median(axis=1).where(rest.count(axis=1)>=10)
    for group in names:
        for t in group.split():
            other=x[group.split()].drop(columns=t)
            b[t]=x[t]-other.mean(axis=1,skipna=False)
    vals=[v.to_numpy() for v in (a,b,x.sub(np.log(i),axis=0),x)]
    flags=[(a>0)&np.isfinite(v) for v in vals for a in [robust(v)]]
    ok=np.logical_and.reduce(flags)&(x.to_numpy()<0)
    for k,v in zip('ABCD',vals):
        for attr in ('signal','accept'):
            assert np.array_equal((ok&(v < -2*robust(v)))[p.first:],sig[k+attr])


def gaps(p):
    g=np.log(p.close[1:,:,0]/p.close[:-1,:,51])
    s=robust(g)
    return ((s>0)&(g < -2*s))[p.first-1:]


def verify114(p,sig):
    raw=history(p)['D']
    g=raw[p.first-1:-1]&gaps(p)
    i=pd.Series(p.market[:,51,3])
    x=pd.DataFrame(p.close[:,:,51])
    l=np.log(x.div(i,axis=0))
    h=l.shift().rolling(50)
    r=np.log(x/x.shift()).to_numpy()
    a=r-np.log(i/i.shift()).to_numpy()[:,None]
    for k,t in zip('ABCD',[(l<h.mean()-h.std()).to_numpy(),(l>h.mean()+h.std()).to_numpy(),
                           (abs(r)<=robust(r))&(abs(a)<=robust(a)),raw]):
        assert np.array_equal(g,sig[k+'signal'])
        assert np.array_equal(g&t[p.first-1:-1],sig[k+'accept'])


def verify115(p,sig):
    raw=gaps(p)
    g,f=p.close[p.first:,:,0],p.close[p.first:,:,1]
    ratio=p.close[p.first-1:-1,:,51]/g
    for k,test in zip('ABCDT',[ratio>((10012*10005)/(9988*9995))**2,(f/g)**2<ratio,f<g,raw,raw]):
        assert np.array_equal(raw,sig[k+'signal'])
        assert np.array_equal(raw&test,sig[k+'accept'])


def verify116(p,sig):
    raw=gaps(p)&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(raw,sig[k+attr])


def parts116(p,sig,b,cfg,ceiling,parts,oracle):
    u=oracle(p,sig,'C',parts[0],cfg,ceiling//2,(2,10,'target','auction'))
    v=oracle(p,sig,'C',parts[1],cfg,ceiling//2,(3,10,'target','current'))
    for field in ('q','debit','credit','fee','net','gross'):
        assert np.array_equal(parts[0][field]+parts[1][field],b[field])
    x=b[b['q']>0]
    assert np.array_equal(x['over_out'],x['q']*100>p.volume[x['day']+p.first,x['j'],x['sell']]*cfg.participation)
    assert np.all(b['debit']+np.ceil(.0005*b['debit']+1)<=ceiling[b['day'],b['j']])
    return u[0]+v[0],u[1]+v[1],u[2]|v[2]


def verify117(p,sig):
    verify116(p,sig)
    ref=p.close[p.first-1:-1,:,51]
    for k,t in zip('ABC',[0,0,1]):
        q=np.sqrt(ref*p.close[p.first:,:,t])
        assert np.allclose(q,sig[k+'target'],equal_nan=True)


def verify118(p,sig):
    raw=history(p)['D'][p.first-1:-1]
    ref=p.close[p.first-1:-1,:,51]
    g=p.close[p.first:,:,0]
    x=pd.DataFrame(np.log(g/ref))
    med=np.full_like(ref,np.nan)
    for j in range(17):
        v=x.drop(columns=j)
        med[:,j]=v.median(axis=1).where(v.count(axis=1)>=10)
    event=raw&gaps(p)&(p.close[p.first:,:,1]<g)&np.isfinite(med)
    h=np.log(pd.DataFrame(p.close[:,:,51]).div(p.market[:,51,3],axis=0))
    w=h.shift().rolling(50)
    low=(h<=w.mean()-w.std()).to_numpy()[p.first-1:-1]
    q=np.sqrt(ref*g)
    for k,target in zip('ABCT',[ref,ref*np.exp(med),np.where(low,np.inf,q),q]):
        assert np.allclose(target[event],sig[k+'target'][event])
    for k in 'ABCDT':
        assert np.array_equal(event,sig[k+'signal'])
        assert np.array_equal(event,sig[k+'accept'])
