"""Independent decision reconstruction for the later second series."""
import numpy as np
import pandas as pd
from k12dev import NAMES
from .verify import gaps,history
from check_signals import robust


def verify119(p,sig):
    raw=gaps(p)&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    x=np.log(p.close[p.first:,:,0]/p.close[p.first-1:-1,:,51])
    raw&=(np.isfinite(x).sum(1)>=11)[:,None]
    groups=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    b=np.zeros_like(raw)
    t=np.zeros_like(raw)
    w=np.ones_like(x)
    for d in np.flatnonzero(raw.any(1)):
        z=pd.Series(x[d]).dropna()
        wide=(z<0).mean()>=2/3
        ids=sorted(np.flatnonzero(raw[d]),key=lambda j:x[d,j])
        for j in ids:
            b[d,j]=z[j]<z.drop(j).quantile(.25)
            if wide:
                t[d,j]=bool(ids.index(j)%2)
                for group in groups:
                    if NAMES[j] in group.split():
                        w[d,j]=1/sum(NAMES[i] in group.split() for i in ids)
    for k in 'ABCD':
        assert np.array_equal(sig[k+'signal'],raw)
        assert np.array_equal(sig[k+'accept'],b if k=='B' else raw)
    assert np.array_equal(sig['Aanchor'],t)
    assert np.array_equal(sig['Cweight'][raw],w[raw])


def verify120(p,sig):
    ref=pd.DataFrame(p.close[:,:,51]).shift().to_numpy()
    g=p.close[:,:,0]
    m=p.close[:,:,9]
    a,b,c,d=[np.log(p.close[:,:,t]/ref) for t in (9,18,36,0)]
    base=(robust(d)>0)&(d < -2*robust(d))
    late=(robust(a)>0)&(a < -2*robust(a))
    raw=base&(p.close[:,:,1]<g)
    tests=[late&(robust(d)>0)&(d>=-2*robust(d)),base&(m>g)&(b<d)&(robust(b)>0),
           raw&(c<d)&(robust(c)>0),raw]
    for k,v in zip('ABCD',tests):
        for attr in ('signal','accept'):
            assert np.array_equal(v[p.first:],sig[k+attr])


def verify121(p,sig):
    raw=history(p)
    x=np.log(p.close[1:,:,51]/p.close[:-1,:,51])
    d=raw['A'][p.first-1:-1]
    g=raw['D'][p.first-1:-1]&gaps(p)
    days=pd.Series(p.calendar).diff().dt.days.to_numpy()[p.first:,None]
    calm=(abs(x)<=robust(x))[p.first-2:-1]
    incomplete=~np.isfinite(p.close[p.first:,:,0]).all(1,keepdims=True)
    for k,mask,yes in [('A',d,days>=3),('B',g,(days>=3)&calm),('C',g,(days>=3)&incomplete),
                       ('D',d,d),('T',g,g)]:
        assert np.array_equal(mask,sig[k+'signal'])
        assert np.array_equal(mask&yes,sig[k+'accept'])


def verify122(p,sig):
    ref=pd.DataFrame(p.close[:,:,51]).shift()
    g=p.close[:,:,0]
    x=pd.DataFrame(np.log(g/ref.to_numpy()))
    f=p.close[:,:,1]
    d=gaps(p)&(f<g)[p.first:]
    a=np.isfinite(p.close[p.first-1:-1,:,1:52]).all(2)&np.isfinite(p.close[p.first:,:,1:4]).all(2)
    r=np.log(p.close[:,:,3]/p.open[:,:,1])
    r[~np.isfinite(p.close[:,:,1:4]).all(2)]=np.nan
    s=robust(r)
    b=x.isna().to_numpy()&(s>0)&(r < -2*s)
    h=np.full_like(r,np.nan)
    for j in range(17):
        v=x.drop(columns=j)
        h[:,j]=x[j]-v.median(axis=1).where(v.count(axis=1)>=10)
    m=pd.Series(p.market[:,51,3]).shift().isna()|pd.Series(p.market[:,1,3]).isna()
    t=robust(h)
    c=m.to_numpy()[:,None]&(h < -2*t)&(t>0)&(x.to_numpy()<0)&(f<g)
    for k,e in zip('ABCD',[d&a,b[p.first:],c[p.first:],d]):
        assert np.array_equal(e,sig[k+'accept'])
        assert np.array_equal(d if k=='A' else e,sig[k+'signal'])


def verify123(p,sig):
    groups=['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']
    def change(a):
        return np.log(a/a.shift(3)).where(a.rolling(4).count()==4)
    x=change(pd.DataFrame(p.close[:,:,51],columns=NAMES))
    index=change(pd.Series(p.market[:,51,3]))
    v=pd.DataFrame(p.low[:,:,1]*p.volume[:,:,1],columns=NAMES)
    v=v.where(np.isfinite(p.close[:,:,53]))
    turn=v*0.
    for key in NAMES:
        t=v[key].dropna()
        recent=pd.Series(t.index,index=t.index).shift(19)
        age=recent.reindex(v.index).ffill().shift(4)
        z=t.rolling(20).median().reindex(v.index).ffill().shift(4)
        turn[key]=z.where(age>=v.index-43)
    a,b,c=[x*np.nan for _ in range(3)]
    for g in groups:
        members=g.split()
        others=x.drop(columns=members)
        for key in members:
            a[key]=x[members].drop(columns=key).mean(axis=1,skipna=False)
            b[key]=others.mean(axis=1).where(others.count(axis=1)>=10)
            weights=turn.drop(columns=key)
            use=weights.notna().any(axis=1)
            names=weights.loc[use].idxmax(axis=1)
            c.loc[use,key]=[x.at[t,j] for t,j in names.items()]
    h=[v.to_numpy() for v in (x-a,x-b,x-c,x.sub(index,axis=0))]
    s=list(map(robust,h))
    ok=(x.to_numpy()<0)&np.logical_and.reduce([np.isfinite(t)&(z>0) for t,z in zip(h,s)])
    for k,t,z in zip('ABCD',h,s):
        for attr in ('signal','accept'):
            assert np.array_equal((ok&(t < -2*z))[p.first-1:-1],sig[k+attr])


def verify124(p,sig):
    raw=history(p)['A']
    h=pd.DataFrame(p.close[:,:,51],columns=NAMES)
    x=np.log(h/h.shift())
    groups=[g.split() for g in ['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']]
    m=x.copy()
    for key in NAMES:
        rest=x.drop(columns=key)
        m[key]=rest.median(axis=1).where(rest.count(axis=1)>=10)
    s=robust(m.to_numpy())
    for k in 'ABCD':
        event=np.zeros_like(raw)
        for group in groups:
            others=[g for g in groups if g!=group]
            opposing=np.logical_and.reduce([x[g].median(axis=1)>0 for g in others])
            for key in group:
                j=NAMES.index(key)
                t=m[key].to_numpy()
                sec=x[[v for v in group if v!=key]].mean(axis=1).to_numpy()
                tests=dict(A=abs(t)<=s[:,j]/2,B=(np.roll(t,1)< -np.roll(s[:,j],1))&(sec<0)&(t>np.roll(t,1)),
                           C=opposing,D=t < -s[:,j]/2)
                event[:,j]=raw[:,j]&tests[k]
        event&=x[sum(groups,[])].notna().all(axis=1).to_numpy()[:,None]
        event&=np.isfinite(m.to_numpy())&(s>0)
        event[1:]&=np.isfinite(m.to_numpy()[:-1])&(s[:-1]>0)
        for attr in ('signal','accept'):
            assert np.array_equal(event[p.first-1:-1],sig[k+attr])


def verify125(p,sig):
    raw=history(p)['A'][p.first-1:-1]
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(raw,sig[k+attr])
        assert np.allclose(p.close[p.first-1:-1,:,51][raw],sig[k+'anchor'][raw])


def flags(p):
    y=history(p)['A'][p.first-1:-1]
    g=gaps(p)&(p.close[p.first:,:,1]<p.close[p.first:,:,0])
    return y,g


def verify126(p,sig):
    y,g=flags(p)
    count=y.astype(int)+g
    for k,test in zip('ABCD',[y&(count==1),g&(count==1),count==2,count>0]):
        assert np.array_equal(count>0,sig[k+'signal'])
        assert np.array_equal(test,sig[k+'accept'])


def verify127(p,sig):
    y,g=flags(p)
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(y,sig[k+attr])
        assert np.array_equal(g,sig[k+'anchor'])


def legs127(p,sig,key,b,cfg,funds,legs,oracle):
    from audit import amount,integer
    from .legs import audit_sum
    assert len(legs)==(3 if key in 'BC' else 2)
    initial=[]
    for i,leg in enumerate(legs[:2]):
        mode='rotate' if key=='D' or (key=='B' and i==1) else 'target'
        h=dict(sig)
        h[key+'weight']=np.full(funds.shape,.5)
        initial.append(oracle(p,h,key,leg,cfg,funds-2,(1,10,mode,'past')))
    for name in ('day','j','buy','q','debit'):
        assert np.array_equal(legs[0][name],legs[1][name])
    allowed=np.zeros_like(funds,bool)
    cash=np.zeros_like(funds)
    start=5 if key=='B' else 12
    for v in legs[1]:
        d,j,n=int(v['day']),int(v['j']),int(v['q'])
        if n==0:
            continue
        a=amount(v['o'],n,cfg.bp)
        assert 2*(integer(a)+integer(a/2000))<=funds[d,j]
        if sig[key+'anchor'][d,j] and v['sell']+1<start+cfg.delay:
            allowed[d,j]=True
            z=amount(v['x'],n,-cfg.bp)
            sold=integer(z)-integer(z/2000)
            cash[d,j]=min(int(funds[d,j])//2,sold) if key=='B' else min(int(funds[d,j]),2*sold)
    if key in 'BC':
        h=dict(sig)
        h[key+'accept']=allowed
        initial.append(oracle(p,h,key,legs[2],cfg,cash,(start,19,'target','past')))
    return audit_sum(p,b,cfg,legs,initial)


def verify128(p,sig):
    y,g=flags(p)
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(y|g,sig[k+attr])
        target=dict(A=1.,B=0.,C=.75,D=.5)[k]
        assert np.array_equal(np.where(y&g,target,.5*y),sig[k+'weight'])
        assert np.array_equal(np.where(y&g,1-target,.5*g),sig[k+'anchor'])


def legs128(p,sig,key,b,cfg,funds,legs,oracle):
    from audit import amount,integer
    from .legs import audit_sum
    verified=[]
    for i,attr in enumerate(['weight','anchor']):
        h=dict(sig)
        w=h[key+attr]
        h[key+'weight']=w
        h[key+'accept']=sig[key+'signal']&(w>0)
        verified.append(oracle(p,h,key,legs[i],cfg,funds-4,(2,25 if i==0 else 10,'target','past')))
    for x,y in zip(*legs):
        total=0
        if x['q'] and y['q']:
            assert x['o']==y['o'] and x['buy']==y['buy']
        for leg in (x,y):
            a=amount(leg['o'],int(leg['q']),cfg.bp)
            total+=integer(a)+integer(a/2000)
        assert total<=funds[x['day'],x['j']]
    return audit_sum(p,b,cfg,legs,verified)


def verify129(p,sig):
    y,g=flags(p)
    for k in 'ABCD':
        for attr in ('signal','accept'):
            assert np.array_equal(y|g,sig[k+attr])
        a=np.where(y,1.,0.)
        b=np.where(g,1.,0.)
        if k=='A':
            a/=2
            b/=2
        if k=='B':
            b[y]=0
        if k in 'CD':
            a[g]=0
        if k=='C':
            a*=8/23
        assert np.array_equal(a,sig[k+'weight'])
        assert np.array_equal(b,sig[k+'anchor'])
        assert (a+b<=1).all()


legs129=legs128


def verify130(p,sig):
    raw=history(p)['A']
    event=np.zeros_like(raw)
    for j in range(17):
        for d in np.flatnonzero(raw[p.first-1:-2,j])+p.first:
            if not event[d-1,j]:
                event[d,j]=True
    p.hold=event
    def past(t):
        value=pd.DataFrame(p.low[:,:,t]*p.volume[:,:,t]).where(np.isfinite(p.close[:,:,53]))
        out=value*np.nan
        for key in value:
            z=value[key].dropna()
            starts=pd.Series(z.index,index=z.index).shift(19).reindex(value.index).ffill().shift()
            out[key]=z.rolling(20).median().reindex(value.index).ffill().shift().where(starts>=value.index-40)
        return out.to_numpy()
    p.liquid=p.low[:,:,6]*p.volume[:,:,6]>=past(6)
    w=np.nan_to_num(past(8)/past(1)).clip(0,1)/2
    for k in 'ABCD':
        assert np.array_equal(event[p.first:],sig[k+'signal'])
        assert np.array_equal(event[p.first:],sig[k+'accept'])
        assert np.allclose(sig[k+'weight'],w[p.first:] if k=='A' else .5)


def legs130(p,sig,key,b,cfg,funds,legs,oracle):
    from .legs import audit_sum
    from audit import amount,integer
    verified=[]
    for i,leg in enumerate(legs):
        mode='earlier' if i==0 and key=='B' else 'liquid' if i==1 and key=='C' else 'hold'
        verified.append(oracle(p,sig,key,leg,cfg,funds-2,(1,25,mode,'past')))
    assert np.array_equal(b['next_net'],legs[0]['next_net']+legs[1]['next_net'])
    assert np.array_equal(legs[0]['q'],legs[1]['q'])
    for row in legs[0][legs[0]['q']>0]:
        x=amount(row['o'],int(row['q']),cfg.bp)
        assert 2*(integer(x)+integer(x/2000))<=funds[row['day'],row['j']]
    return audit_sum(p,b,cfg,legs,verified)


def verify131(p,sig):
    y,z=flags(p)
    p.ya,p.za=y,z
    g=np.log(p.close[p.first:,:,0]/p.close[p.first-1:-1,:,51])
    wide=np.array([len(row)>=11 and np.mean(row<0)>=2/3 for row in
                   [v[np.isfinite(v)] for v in g]])
    p.wa=np.tile(wide[:,None],(1,17))
    for k in 'ABCD':
        assert np.array_equal(y|z,sig[k+'signal'])


def legs131(p,sig,key,b,cfg,funds,legs,oracle):
    from .legs import audit_sum
    groups=[g.split() for g in ['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']]
    h=dict(sig)
    h[key+'accept']=p.ya
    a=oracle(p,h,key,legs[0],cfg,funds//2,(1,25,'target','past'))
    z=p.za.copy()
    if key=='A':
        for d,j in zip(*np.nonzero(z)):
            group=next((x for x in groups if NAMES[j] in x),[NAMES[j]])
            if any(a[2][d,NAMES.index(t)] for t in group):
                z[d,j]=False
    if key=='C':
        z[p.wa&a[2]]=False
    if key=='B':
        h[key+'weight']=np.where(p.wa,.5,1.)
    h[key+'accept']=z
    v=oracle(p,h,key,legs[1],cfg,funds//2,(2,10,'target','past'))
    return audit_sum(p,b,cfg,legs,[a,v])


def verify132(p,sig):
    from .verify import old_median
    h=pd.DataFrame(p.close[:,:,51])
    raw=np.log(h/h.shift())
    x=raw.shift().to_numpy()
    g=np.log(p.close[:,:,0]/h.shift().to_numpy())
    years=p.calendar.year
    train=(years==2015)|(years==2016)
    def fit(q,n):
        window=pd.DataFrame(q)
        center=window.median()
        scale=(window-center).abs().median()*1.4826
        return center.to_numpy(),scale.where(window.count()>=n).to_numpy()
    center,s=fit(raw.loc[train],250)
    _,b=fit(g[train],250)
    r=robust(x)
    a=robust(g)
    v=old_median(x)
    restart=(pd.Series(p.calendar).diff().dt.days>3).cumsum()
    count=pd.DataFrame(g).notna().astype(int)
    ok=(count.groupby(restart).cumsum()-count).to_numpy()>=20
    first=p.close[:,:,1]<p.close[:,:,0]
    for year in np.unique(years[years>=2017]):
        _,adapt=fit(raw.loc[years==year-1],120)
        i=years==year
        valid=np.isfinite(x[i]+g[i])&(r[i]>0)&(a[i]>0)&(s>0)&(b>0)&(adapt>0)
        for k in 'ABCD':
            move=(x[i]<0)&(x[i]<(v[i] if k=='D' else center)-2*dict(A=s,B=adapt,C=s,D=r[i])[k])
            gap=(g[i]< -2*(a[i] if k=='D' else b))&first[i]
            if k=='C':
                gap &=ok[i]
            for attr in ('signal','accept'):
                assert not sig[k+attr][p.days.year<2017].any()
                assert np.array_equal((move|gap)&valid,sig[k+attr][p.days.year==year])


def verify133(p,sig):
    y,g=flags(p)
    h=pd.DataFrame(p.close[:,:,51])
    price=h.shift().to_numpy()
    x=np.log(h/h.shift()).to_numpy()
    calm=(abs(x)<=robust(x))[p.first-1:-1]
    z=np.log(p.close[p.first:,:,0]/price[p.first:])
    n=np.isfinite(z).sum(1)
    b=((z<0).sum(1)/n.clip(min=1))[:,None]
    e=(y|g)&(n>=11)[:,None]
    f=p.close[p.first:,:,1]
    tests=[g&(b>=1/3)&(b<=2/3),y&(f>price[p.first:])&(b<2/3),g&calm,e]
    for k,v in zip('ABCD',tests):
        assert np.array_equal(e,sig[k+'signal'])
        assert np.array_equal(e&v,sig[k+'accept'])


def verify134(p,sig):
    raw=history(p)['A']
    h=p.close[:,:,51]
    g=p.close[:,:,0]
    f=p.close[:,:,1]
    x=np.log(g[1:]/h[:-1])
    s=robust(x)
    score=x/np.where(s>0,s,np.nan)
    z=(score < -2)&(f[1:]<g[1:])
    event=z|raw[:-1]
    sector=[t.split() for t in ['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']]
    for d in range(p.first,len(h)):
        i=d-1
        day=d-p.first
        names=np.flatnonzero(z[i])
        if len(names):
            j=min(names,key=lambda t:score[i,t])
        def length(t):
            r=h[d-4:d,t]
            if np.isfinite(r).all():
                return int(np.cumprod(np.diff(r)[::-1]<0).sum())
        def auction(t):
            a=p.low[d-40:d,t,0]*p.volume[d-40:d,t,0]
            vals=a[np.isfinite(a+p.close[d-40:d,t,-1])]
            return np.median(vals[-20:]) if len(vals)>=20 else np.nan
        for k,r in zip('ABC','XYZ'):
            candidates=[]
            for t in range(17) if len(names) else ():
                if not (-2<=score[i,t]<0 and np.isfinite(f[d,t])):
                    continue
                if k=='A' and length(j) is not None and length(j)==length(t):
                    dist=abs(score[i,j]-score[i,t])/3
                elif k=='B' and f[d,t]<g[d,t]:
                    dist=abs(np.log(auction(j))-np.log(auction(t)))/np.log(2)
                elif k=='C' and any(NAMES[j] in a and NAMES[t] in a for a in sector):
                    dist=abs(event[i-20:i,j].sum()-event[i-20:i,t].sum())/2
                else:
                    continue
                if dist<=1:
                    candidates.append((dist,t))
            for key,ids in [(k,[j] if candidates else []),(r,[min(candidates)[1]] if candidates else [])]:
                assert list(np.flatnonzero(sig[key+'accept'][day]))==ids
                assert set(np.flatnonzero(sig[key+'signal'][day]))==({j,min(candidates)[1]} if candidates else set())


def verify135(p,sig):
    raw=history(p)
    h=np.log(p.close[1:,:,0]/p.close[:-1,:,51])
    s=robust(h)[p.first-1:]
    g=h[p.first-1:]
    ok=raw['D'][p.first-1:-1]&(s>0)&np.isfinite(g+p.close[p.first:,:,1])
    a=raw['A'][1:]&~raw['A'][:-1]
    y,z=flags(p)
    rng=np.random.default_rng(13501)
    rng.random(p.first*17)
    groups=[[NAMES.index(t) for t in group.split()] for group in
            ['SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM']]
    for d in range(len(ok)):
        row=rng.random(17)
        b,t=[],[]
        for group in groups:
            if all(ok[d,j] for j in group):
                for i,j in enumerate(group):
                    if z[d,j]:
                        b.append(j)
                        t.append(group[(i+1)%len(group)])
        ids=np.flatnonzero(ok[d]&(y[d]|z[d]))
        c=[min(ids,key=lambda j:(not z[d,j],j))] if len(ids) else []
        u=[min(ids,key=lambda j:row[j])] if len(ids) else []
        i=d+p.first-2
        for k,r in zip('AXBTCU',[np.flatnonzero(ok[d]&a[i]),np.flatnonzero(ok[d]&a[i-5]),b,t,c,u]):
            for attr in ('signal','accept'):
                assert set(np.flatnonzero(sig[k+attr][d]))==set(r)
