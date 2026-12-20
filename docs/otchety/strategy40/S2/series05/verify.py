"""Independent schedule, cash and exclusions, using the archived fractional ledger."""
import json
from fractions import Fraction
import numpy as np
from k12dev import TEMP,sha,write,NAMES
from book import SCENARIOS
from audit import check_metrics,sampling
from rules65 import read as payouts
from series02.reference import read
from series04.verify import replay,settled,reserve


def stress(a,split):
    result=a.copy()
    sums=list(map(int,a.sum(1)))
    for _ in range(3):
        i=sums.index(max(sums))
        result[i]=0
        sums[i]=-10**25
    t=list(map(int,result.sum(0)))
    result[:,t.index(max(t))]=0
    return [int(z.sum())/100 for z in (result[:split],result[split:])]


def audit(p,name,n,output,folder):
    records=[x for x in map(json.loads,(folder/'journal.jsonl').read_text().splitlines()) if x['id']==name]
    assert [x['state'] for x in records]==['START','COMPLETE']
    loc=TEMP/name
    for k,v in records[1]['output'].items():
        assert sha(loc/k)==v
    result=json.loads((loc/'summary.json').read_text())
    assert result['number']==n and result['reference_sha']==sha(TEMP/'calendar02a'/'reference.npz')
    with np.load(loc/'signals.npz') as data:
        sig=dict(data)
    assert np.array_equal(sig['days'],p.days.values) and np.array_equal(sig['rf'],p.rf)
    methods=globals()
    if n>=252:
        from . import verify_final
        methods=vars(verify_final)
    elif n>=242:
        from . import verify_orders
        methods=vars(verify_orders)
    elif n>=230:
        from . import verify_loss
        methods=vars(verify_loss)
    entry=methods['verify'+str(n)](p,sig)
    active_ref,ref=read(p.days)
    p.payouts={}
    for v in payouts().itertuples():
        d=(p.calendar<=v.last_cum_date).sum()-p.first
        key=d,NAMES.index(v.ticker)
        p.payouts[key]=p.payouts.get(key,Fraction(0))+Fraction(str(v.dps_rub))
    totals,errors,checks={},[],{}
    for sc,cfg in SCENARIOS.items():
        p.scenario=cfg
        report=result['scenarios'][sc]
        with np.load(loc/(sc+'.npz')) as file:
            books=dict(file)
        if getattr(p,'training',False):
            p.history=books['D']
        wallets={k:settled(b,cfg,len(p.days)) for k,b in books.items()}
        totals[sc]={}
        money={}
        indexed={}
        for k,b in books.items():
            group,=[g for g in result['groups'] if k in g]
            funds=np.minimum(cfg.reserve,np.min([wallets[t] for t in group],axis=0))
            restore=split_replay if isinstance(entry[k],np.ndarray) else replay
            net,exp,active,r,cost,claims=restore(p,sig,b,k,cfg,entry[k],funds)
            errors.append(check_metrics(p,cfg,net,exp,active,report['arms'][k]))
            v=report['extra'][k]
            assert abs(cost-v['interest'])<1.e-6 and claims==round(100*v['claims'])
            assert np.allclose(v['market'],[np.nansum(x)/100 for x in np.split(r,[p.split])],atol=1.e-6,rtol=0)
            totals[sc][k]=[len(b),active.sum(),net.sum()]
            money[k]=net
            indexed[k]=r
            if sc=='base':
                a=result['attribution'][k]
                same=active.any(1)&active_ref
                own=active.any(1)&~active_ref
                assert (a['dates'],a['additional'])==(same.sum(),own.sum())
                assert net[same].sum()==round(100*a['net']) and net[own].sum()==round(100*a['outside'])
                assert abs(ref[same].sum()-a['bi'])<1.e-6
                assert abs(ref[~active.any(1)].sum()-a['bi_only'])<1.e-6
        for k,d,shift in result['pairs']:
            for label,table in [('cut',money[k]),('delta_cut',money[k]-money[d])]:
                assert stress(table,p.split)==report['extra'][k][label]
            daily=(money[k]-money[d]).sum(axis=1)
            t=report['tests'][k]
            unit=cfg.capital//100
            assert np.allclose([a.mean()/unit for a in np.split(daily,[p.split])],t['halves'])
            if sc=='base':
                checks[k]={}
                for size in (10,21,42):
                    lb,pv=sampling(daily+round(shift*unit),p.split,size)
                    checks[k][size]=(lb/unit,pv)
                    other=t['blocks'][str(size)]
                    assert abs(lb/unit-other['lb'])<1.e-10 and pv==other['p']
    record=dict(source=name,summary=sha(loc/'summary.json'),max_error=max(errors),totals=totals,
                bootstrap=checks,comparisons=len(errors)*4)
    write(output/'audit.json',record)
    print(name,record['comparisons'],max(errors),totals['base'])


def morning(p):
    from series03.verify_orders import up
    x,s,e=up(p)
    return x,s,np.roll(reserve(p,e,5),1,0)


def confirm(p,sig,k,x,s,e,allow=None,deadline=224):
    for name,val in [('reference',p.close[:,:,45]),('scale',s),('shock',x)]:
        assert np.allclose(sig[k+name],val[p.first-1:-1],atol=1.e-12,rtol=0,equal_nan=True)
    assert np.array_equal(sig[k+'signal'],e[p.first:])
    assert np.array_equal(sig[k+'accept'],(e if allow is None else allow)[p.first:])
    assert np.isposinf(sig[k+'target']).all()
    assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==deadline)


def verify218(p,sig):
    x,s,e=morning(p)
    for i,j in zip(*np.where(e)):
        e[i,j]=p.close[i,j,0]>p.close[i,j,1]
    for k in 'ABCD':
        confirm(p,sig,k,x,s,e)
    p.quick=46
    p.attempted=lambda k,i,j,o,q,cfg:k=='D'
    return dict(A=2,B=8,C=46,D=2)


def verify219(p,sig):
    x,s,e=morning(p)
    a,b,c=(np.zeros_like(e) for _ in range(3))
    for i,j in zip(*np.where(e)):
        g,f=p.close[i,j,:2]
        prev=p.close[i-1,j,45]
        a[i,j]=g>f
        b[i,j]=prev>g<=f
        c[i,j]=g<f and prev<f
    for k,w in zip('ABCD',[a,b,c,e]):
        confirm(p,sig,k,x,s,e,w)
    return dict.fromkeys('ABCD',2)


def verify220(p,sig):
    from series03.verify_orders import up
    from series03.verify import check
    z,s,u=up(p)
    e=reserve(p,u,5)
    d=np.roll(e,1,0)
    hit=d&(p.close[:,:,1]<p.close[:,:,0])
    confirm(p,sig,'A',z,s,d,hit)
    for k in 'BCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
    for i,j in zip(*np.where(e)):
        a=hit[i+1,j]
        for k,r in zip('BCD',(278 if a else 56,278,62 if a else 56)):
            assert sig[k+'anchor'][i-p.first,j]==r
    return dict(A=2,B=46,C=46,D=46)


def verify221(p,sig):
    x,s,e=morning(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    for i,j in zip(*np.where(e)):
        g,*v=p.close[i,j,:7]
        if not np.isfinite(g+sum(v)):
            e[i,j]=False
            continue
        a[i,j]=v[-1]<g
        b[i,j]=min([g]+v[:-1])>v[-1] and any(t>g for t in v[:-1])
        c[i,j]=all(abs(t-g)<=g*.0025 for t in v[:3]) and v[-1]<g*.9975
    for k,w in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,x,s,e,w)
    return dict.fromkeys('ABCD',7)


def verify222(p,sig):
    z,s,e=morning(p)
    accept={k:np.zeros_like(e) for k in 'ABCD'}
    for i,j in zip(*np.where(e)):
        prices=list(p.close[i-1,j,-6:])
        g,f=p.close[i,j,:2]
        o=p.open[i,j,1]
        if not np.isfinite(sum(prices)+f+o+g):
            e[i,j]=False
            continue
        mid=sum(Fraction(str(v)) for v in prices)/6
        for k,r in zip('ABCD',(prices[-1],o,mid,g)):
            accept[k][i,j]=Fraction(str(f))<(r if k=='C' else Fraction(str(r)))
    for k,a in accept.items():
        confirm(p,sig,k,z,s,e,a)
    return dict.fromkeys('ABCD',2)


def verify223(p,sig):
    z,s,u=morning(p)
    a,b,c,e=[np.zeros_like(u) for _ in range(4)]
    for i,j in zip(*np.where(u)):
        g,f=p.close[i,j,:2]
        low=p.low[i-1,j,-6:]
        m=p.close[i-1,j,-1]
        if f<g and np.isfinite(sum(low)+m):
            e[i,j]=True
            if g>m:
                a[i,j]=f>m
                b[i,j]=not a[i,j]
            elif g<m:
                c[i,j]=all(v>f for v in low)
    for k,w in zip('ABCD',(a,b,c,e)):
        confirm(p,sig,k,z,s,e,w)
    return dict.fromkeys('ABCD',2)


def rank(row,valid):
    ids=np.flatnonzero(valid)
    mask=np.zeros_like(valid)
    if len(ids)>=13:
        top=sorted(ids,key=lambda j:(-row[j],j))[:(len(ids)+2)//3]
        mask[top]=True
    return mask


def prior_signals(p,sig,levels):
    from series03.verify import impulses,block
    x,s,e=next(impulses(p))
    initial=block(p,e)
    for k,m in zip('ABCD',levels):
        t=np.roll(reserve(p,initial&m,5),1,0)
        t&=p.close[:,:,0]>p.close[:,:,1]
        confirm(p,sig,k,x,s,t)
    return dict.fromkeys('ABCD',2)


def verify224(p,sig):
    import pandas as pd
    y=pd.DataFrame(p.close[:,:,45]).shift()
    peak=y.rolling(252).max()
    a,b=[np.zeros_like(p.close[:,:,0],bool) for _ in range(2)]
    valid=np.isfinite(peak.values)
    for i,(high,ret) in enumerate(zip((y/peak).values,(y/y.shift(126)).values)):
        a[i]=rank(high,valid[i])
        b[i]=rank(ret,valid[i])
    band=y.rolling(50)
    d=(y>band.mean()+band.std()).values&(band.std().values>0)&valid&(valid.sum(1)[:,None]>=13)
    return prior_signals(p,sig,(a,b,a&~b,d))


def verify225(p,sig):
    import pandas as pd
    y=pd.DataFrame(p.close[:,:,45]).shift()
    prior=y.shift(20).rolling(43).max()
    later=y.shift().rolling(19).max()
    d=y>=.95*y.rolling(63).max()
    a=d&(later<prior)&(prior<y)
    b=d&(y<prior)&(later<=prior)&(y>y.shift())
    c=d&(y>prior)&(y.shift()>prior)&(y.shift(2)>prior)
    return prior_signals(p,sig,[v.values for v in [a,b,c,d]])


def verify226(p,sig):
    import pandas as pd
    y=pd.DataFrame(p.close[:,:,45]).shift()
    valid=y.rolling(61).count().values==61
    u=np.log(y/y.shift(60)).values
    past=np.log(y.shift(5)/y.shift(60)).values
    peak=np.log(y/y.shift()).rolling(60).max().values
    a,b,d=[np.zeros_like(valid) for _ in range(3)]
    for i in np.flatnonzero(valid.sum(1)>=13):
        a[i]=rank(past[i],valid[i])&(past[i]>0)
        d[i]=rank(u[i],valid[i])&(u[i]>0)
        for j in np.flatnonzero(valid[i]&(u[i]>0)):
            b[i,j]=sum(p.close[t,j,45]>p.close[t-5,j,45] for t in range(i-1,i-61,-5))>=8
    return prior_signals(p,sig,(a,b,d&(peak<u/2),d))


def verify227(p,sig):
    import pandas as pd
    from series04.verify_path import sectors
    y=pd.DataFrame(p.close[:,:,45]).shift()
    market=pd.Series(p.market[:,45,3]).shift()
    ok=y.rolling(61).count().values==61
    ok[market.rolling(61).count().values!=61]=False
    r=(y/y.shift(60)).values
    q=(market/market.shift(60)).values
    a,b,c,d=[np.zeros_like(ok) for _ in range(4)]
    for i in np.flatnonzero(ok.sum(1)>=13):
        d[i]=rank(r[i],ok[i])&(r[i]>1)
        a[i]=ok[i]&(r[i]>max(1,q[i]))
        c[i]=ok[i]&(r[i]>q[i])&(q[i]<1)
        for group in sectors():
            if ok[i,group].all():
                j=max(sorted(group),key=lambda j:r[i,j])
                b[i,j]=r[i,j]>1 and r[i,j]>min(r[i,group])
    return prior_signals(p,sig,(a,b,c,d))


def verify228(p,sig):
    import pandas as pd
    from fractions import Fraction
    y=p.close[:,:,45]
    m=p.market[:,45,3]
    mean=pd.DataFrame(y).shift().rolling(20).mean().values
    good=y>mean
    for t,j in zip(*np.where(abs(y-mean)<1.e-10*y)):
        good[t,j]=Fraction(str(y[t,j]))>sum(Fraction(str(a)) for a in y[t-20:t,j])/20
    output=[np.zeros_like(y,bool) for _ in range(4)]
    for i in range(p.first,len(y)):
        names=np.flatnonzero(np.isfinite(y[i-80:i]).all(0))
        if len(names)<13 or not np.isfinite(m[i-61:i]).all():
            continue
        scores={}
        for j in names:
            price=y[i-61:i,j]
            high=low=span=0
            for value in price:
                high=max(high,value)
                low=low+1 if value<high else 0
                span=max(span,low)
            week=sum(y[t,j]/y[t-5,j]>m[t]/m[t-5] for t in range(i-1,i-61,-5))
            scores[j]=week,good[i-60:i,j].sum(),-span,price[-1]/price[0]
        for a,out in enumerate(output):
            selected=sorted(names,key=lambda j:(-scores[j][a],-scores[j][-1],j))
            for j in selected[:(len(names)+2)//3]:
                out[i,j]=scores[j][-1]>1
    return prior_signals(p,sig,output)


def verify229(p,sig):
    a,b,c,d=[np.zeros_like(p.close[:,:,45],bool) for _ in range(4)]
    for i in range(p.first,len(d)):
        w=p.close[i-61:i,:,45]
        d[i]=np.isfinite(w.sum(0))&(w[-1]>w[0])
        for j in np.flatnonzero(d[i]):
            v=w[::5,j]
            highs=np.maximum.accumulate(v)
            c[i,j]=np.count_nonzero((v[:-1]<highs[:-1])&(v[1:]==highs[1:]))>=2
            minimum=[]
            falls=[]
            peak=None
            for t in range(1,12):
                if v[t]>max(v[t-1],v[t+1]):
                    a[i,j]=len(minimum)>1 and minimum[-1]>minimum[-2]
                    peak=v[t]
                elif v[t]<min(v[t-1],v[t+1]):
                    minimum.append(v[t])
                    if peak is not None:
                        falls.append((peak,v[t]/peak))
                        peak=None
            if len(falls)>=2:
                (h1,r1),(h2,r2)=falls[-2:]
                b[i,j]=h1<v[-1] and h2<v[-1] and r1<r2
    return prior_signals(p,sig,(a,b,c,d))


def split_replay(p,sig,b,key,cfg,entries,funds):
    idx=sig[key+'signal']
    assert np.array_equal(entries,sig[key+'entry'])
    assert np.array_equal(np.column_stack(np.where(idx)),np.column_stack([b['day'],b['j']]))
    if hasattr(p,'retry_slots'):
        entries=p.retry_slots(key,b,entries,cfg)
    assert np.array_equal(b['buy'],entries[idx]+cfg.delay)
    net=np.zeros_like(idx,dtype=np.int64)
    exposure=np.zeros_like(idx,dtype=float)
    active=np.zeros_like(idx)
    residual=np.full(idx.shape,np.nan)
    interest=claims=0
    for slot in np.unique(entries[idx]):
        section=dict(sig)
        section[key+'signal']=idx&(entries==slot)
        rows=b[entries[idx]==slot]
        if hasattr(p,'variable_fallback'):
            p.exit_fallback=p.variable_fallback(key,slot)
        n,x,a,r,c,h=replay(p,section,rows,key,cfg,int(slot),funds)
        assert not (active&a).any()
        active|=a
        net+=n
        exposure+=x
        residual[a]=r[a]
        interest+=c
        claims+=h
    return net,exposure,active,residual,interest,claims
