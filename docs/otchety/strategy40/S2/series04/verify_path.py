"""Independent calculation of multi-session reference changes."""
import numpy as np
import pandas as pd
from check_signals import robust
from series02.verify import old_median
from .verify import reserve


def components(p):
    y=pd.DataFrame(p.close[:,:,45])
    i=pd.Series(p.market[:,45,3])
    x=np.log(y/y.shift(5))
    u=np.log(i/i.shift(5))
    valid=(y.diff()<0).rolling(5).sum()>=4
    base=(x<0)&valid&(y.rolling(6).count()==6)
    return y,i,x,u,base


def delayed(p,sig,k,z,base):
    s=robust(z)
    a=base&(z<0)&(z<old_median(z)-2*s)&(s>0)
    check_delay(p,sig,k,z,s,a)


def check_delay(p,sig,k,z,s,a,allow=None):
    e=np.roll(reserve(p,a,5),1,0)
    accept=e if allow is None else e&np.roll(allow,1,0)
    for field,v in [('signal',e),('accept',accept)]:
        assert np.array_equal(sig[k+field],v[p.first:])
    for name,v in [('shock',z),('scale',s),('reference',p.close[:,:,45])]:
        assert np.allclose(sig[k+name],v[p.first-1:-1],equal_nan=True,rtol=0,atol=1.e-12)
    assert np.isposinf(sig[k+'target']).all()
    assert np.all(sig[k+'weight']==1) and np.all(sig[k+'anchor']==224)


def verify186(p,sig):
    y,i,x,u,base=components(p)
    d=np.log(y/y.shift())
    m=np.log(i/i.shift())
    b=d.rolling(60).cov(m).div(m.rolling(60).var(),axis=0).shift(5)
    r=np.log(y/p.open[:,:,1]).sub(np.log(i/p.market[:,1,0]),axis=0)
    h=r.rolling(5).sum()
    diff=x.sub(u,axis=0)
    for k,w in zip('ABCD',(x-b.mul(u,axis=0),diff,h,diff)):
        a=base.to_numpy().copy()
        if k=='B':
            a&=u.values[:,None]>0
        delayed(p,sig,k,w.values,a)
    return {k:8 for k in 'ABCD'}


def sectors():
    from k12dev import NAMES
    return [[NAMES.index(h) for h in g.split()] for g in
            ('SBER VTBR','HYDR IRAO OGKB','LKOH NVTK TATN','MTSS RTKM')]


def verify187(p,sig):
    y,i,x,u,base=components(p)
    d=np.log(y/y.shift())
    a,b,c=[pd.DataFrame(np.nan,index=x.index,columns=x.columns) for _ in range(3)]
    use=np.zeros(len(y.columns),bool)
    for g in sectors():
        for j in g:
            use[j]=True
            b[j]=x[[h for h in g if h!=j]].mean(axis=1,skipna=False)
    for j in x.columns:
        other=x.drop(columns=j)
        a[j]=other.mean(axis=1).where(other.count(1)>=12)
        loss=(d.sub(d[j],axis=0)**2).rolling(60).sum().shift(5)
        loss[j]=np.nan
        w=loss.fillna(np.inf)
        cols=w.idxmin(1).values
        c[j]=np.where(np.isfinite(w.min(1)),x.values[np.arange(len(y)),cols],np.nan)
    for k,r in zip('ABCD',(x-a,x-b,x-c,x.sub(u,axis=0))):
        delayed(p,sig,k,r.values,base.values&use)
    return {k:8 for k in 'ABCD'}


def verify188(p,sig):
    from .verify import weekly
    z,s,u=next(weekly(p))
    y=p.close[:,:,45]
    masks={k:np.zeros_like(u) for k in 'ABCDTU'}
    for g in sectors():
        last=[-10]*3
        for i in range(p.first,len(y)-5):
            if not np.isfinite(y[i-5:i+1,g]).all():
                continue
            names=sorted(g,key=lambda j:(z[i,j],j))
            j=names[0]
            if not u[i,j]:
                continue
            a=np.diff(np.log(y[i-5:i+1,j]))
            b=np.diff(np.log(y[i-5:i+1,names[1:]]),axis=0).mean(1)
            first=lambda x: next((h for h,r in enumerate(x) if r<0),5)
            keep=[first(a)<first(b),b[-2]<0<b[-1] and a[-1]<0,
                  sum(b)<0 and all(sum(a[:h])<sum(b[:h]) for h in (3,4,5))]
            for h,(k,d) in enumerate(zip('ABC','DTU')):
                if keep[h] and i-last[h]>5:
                    masks[k][i,j]=masks[d][i,names[1]]=True
                    last[h]=i
    for k,m in masks.items():
        check_delay(p,sig,k,z,s,m)
    return {k:8 for k in masks}


def verify189(p,sig):
    from .verify import weekly
    z,s,_=next(weekly(p))
    y=p.close[:,:,45]
    i=p.market[:,45,3]
    x=np.log(pd.Series(i)/pd.Series(i).shift()).values[:,None]
    r=robust(x)
    down=((x<0)&(r>0)&(x<old_median(x)-r))[:,0]
    masks={k:np.zeros_like(z,bool) for k in 'ABCDTU'}
    last={k:-10 for k in 'ABC'}
    for t in range(p.first,len(i)-5):
        if not any(down[t-4:t]) or not np.isfinite(i[t-5:t+1]).all():
            continue
        h=t-5+np.argmin(i[t-5:t])
        if i[h]>=min(i[t-5],i[t]):
            continue
        names=[j for j in range(len(y[t])) if z[t,j]<0 and np.isfinite(y[t-5:t+1,j]).all()]
        if len(names)<3:
            continue
        ref=sorted(names,key=lambda j:z[t,j])[(len(names)-1)//2]
        scores={k:[] for k in 'ABC'}
        for j in names:
            if sum(y[q,j]/y[q-1,j]<i[q]/i[q-1] for q in range(h+1,t+1))>=2:
                scores['A'].append((z[t,j],j))
            growth=y[t,j]/y[h,j]
            if growth<i[t]/i[h]:
                scores['B'].append((growth,j))
            if all(abs(np.log(p.open[q,j,1]/y[q-1,j]))<=.01 for q in range(t-4,t+1)):
                scores['C'].append((z[t,j],j))
        for k,d in zip('ABC','DTU'):
            if t-last[k]>5 and scores[k]:
                j=min(scores[k])[1]
                masks[k][t,j]=masks[d][t,ref]=True
                last[k]=t
    for k,m in masks.items():
        check_delay(p,sig,k,z,s,m)
    return {k:8 for k in masks}


def loss_set(p):
    from .verify import weekly
    z,s,e=next(weekly(p))
    for i,j in zip(*np.where(e)):
        e[i,j]=np.isfinite(p.close[i-5:i+1,j,45]).all()
    return z,s,e


def filtered(p,sig,z,s,u,masks):
    e=reserve(p,u,5)
    for k,m in zip('ABCD',(*masks,u)):
        check_delay(p,sig,k,z,s,e,m)
    return {k:8 for k in 'ABCD'}


def verify190(p,sig):
    z,s,e=loss_set(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    y=p.close[:,:,45]
    index=p.market[:,45,3]
    for i,j in zip(*np.where(e)):
        v=y[i-24:i-4,j]
        w=index[i-24:i-4]
        if i<24 or not np.isfinite(v+w).all() or not np.isfinite(index[i]):
            e[i,j]=False
            continue
        a[i,j]=v[-1]/w[-1]>=max(v/w)
        b[i,j]=np.log(v[-1]/v[-6])> -z[i,j]
        c[i,j]=index[i]>w[-1] and abs(np.log(v[-1]/v[0]))<=.5*np.ptp(np.log(v))
    return filtered(p,sig,z,s,e,(a,b,c))


def verify191(p,sig):
    z,s,e=loss_set(p)
    v=pd.DataFrame(np.nansum(p.low[:,:,1:46]*p.volume[:,:,1:46],axis=-1))
    v=v.where(np.isfinite(p.close[:,:,1:46]).sum(2)>=40)
    w=v.rolling(5).sum()
    q=abs(z)/w.where(w>0)
    ref=v.shift(2).rolling(3).mean()
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    for i,j in zip(*np.where(e)):
        if i<124 or not np.isfinite(q.iat[i,j]):
            e[i,j]=False
            continue
        x,y=[r.iloc[i-124:i-4,j].dropna().to_numpy()[-60:] for r in (w,q)]
        if min(len(x),len(y))<60:
            e[i,j]=False
            continue
        a[i,j]=w.iat[i,j]>np.median(x)
        b[i,j]=q.iat[i,j]<np.median(y)
        c[i,j]=v.iat[i-1,j]<ref.iat[i,j]<v.iat[i,j]
    return filtered(p,sig,z,s,e,(a,b,c))


def verify192(p,sig):
    z,s,e=loss_set(p)
    a,b,c=[np.zeros_like(e) for _ in range(3)]
    y=p.close[:,:,45]
    for i,j in zip(*np.where(e)):
        o=p.open[i-4:i+1,j,1]
        if not np.isfinite(o).all():
            e[i,j]=False
            continue
        gap=sum(np.log(o/y[i-5:i,j]))
        regular=sum(np.log(y[i-4:i+1,j]/o))
        assert abs(z[i,j]-gap-regular)<1.e-12
        a[i,j]=gap<regular
        b[i,j]=regular<gap
        c[i,j]=min(gap,regular)<0<max(gap,regular)
    return filtered(p,sig,z,s,e,(a,b,c))


def extended(p,sig):
    from series03.verify_orders import up
    from series03.verify import check
    z,s,u=up(p)
    e=reserve(p,u,5)
    for k in 'ABCD':
        check(p,sig,k,z,s,e)
        assert np.all(sig[k+'weight']==1)
    return e


def verify193(p,sig):
    e=extended(p,sig)
    y=p.close[:,:,45]
    v=np.log(y/p.market[:,45,3,None])
    m=pd.DataFrame(v).shift().rolling(20).mean().values
    for t,j in zip(*np.where(e)):
        due=dict.fromkeys('ABCD',56)
        if p.close[t+1,j,1]<p.close[t+1,j,0]:
            dates=range(t+1,t+5)
            under=v[t,j]<m[t,j]
            hits=[[i for i in dates if under and v[i,j]>=m[t,j]],
                  [i for i in dates if under and v[i,j]>=m[i,j]],
                  [i for i in dates if y[i,j]>=y[t-1,j]],[]]
            due={k:(54*(min(q)-t)+46 if q else 278) for k,q in zip('ABCD',hits)}
        for k,r in due.items():
            assert sig[k+'anchor'][t-p.first,j]==r
    return {k:46 for k in 'ABCD'}


def conditional(p,sig,method):
    e=extended(p,sig)
    for i,j in zip(*np.where(e)):
        bound=278 if p.close[i+1,j,1]<p.close[i+1,j,0] else 56
        for k in 'ABCD':
            assert sig[k+'anchor'][i-p.first,j]==bound
    p.expected=method
    return {k:46 for k in 'ABCD'}


def verify194(p,sig):
    def expected(k,t,j,opening,q,pay,cfg,bound):
        if k=='D' or bound==56:
            return bound
        y=p.close[:,:,45]
        r=y[t:t+5,j]/p.market[t:t+5,45,3]
        low=r[0]
        group=next(([h for h in g if h!=j] for g in sectors() if j in g),[])
        for i in range(t+1,t+5):
            n=i-t
            if k=='A' and y[i,j]<opening and r[n]<low:
                return 54*n+46
            if k=='B' and n>1 and all(a<opening for a in y[i-1:i+1,j]):
                return 54*n+46
            if k=='C' and group:
                m=np.prod(y[i,group]/y[t,group])**(1/len(group))
                if m>1 and y[i,j]/y[t,j]/m<=y[t,j]/y[t-1,j]:
                    return 54*n+46
            low=min(low,r[n])
        return bound
    return conditional(p,sig,expected)


def verify195(p,sig):
    from audit import amount,integer
    def expected(k,t,j,opening,q,pay,cfg,bound):
        if k=='D' or bound==56:
            return bound
        y=p.close[t-1:t+5,j,45]
        debit=integer(amount(opening,q,cfg.bp))
        last=[]
        cost=0.
        for h in range(1,5):
            cost+=debit*p.rf[t-p.first+h]
            if not np.isfinite(y[h+1]):
                continue
            sale=amount(y[h+1],q,-cfg.bp)
            net=integer(sale)-integer(sale/2000)-pay-cost
            if (k=='A' and net>=0 or k=='B' and y[0]>opening and y[h+1]>=(opening+y[0])/2
                    or k=='C' and any(v>0 for v in last) and net<=0):
                return h*54+46
            last.append(net)
        return bound
    return conditional(p,sig,expected)


def verify196(p,sig):
    e=extended(p,sig)
    y=p.close[:,:,45]
    i=p.market[:,45,3]
    v=np.log(y/i[:,None])
    for t,j in zip(*np.where(e)):
        due=dict.fromkeys('ABCD',56)
        if p.close[t+1,j,1]<p.close[t+1,j,0]:
            due=dict.fromkeys('ABCD',278)
            level=v[t-20:t,j].mean()
            group=next((g for g in sectors() if j in g),[])
            prev=y[t-5:t,j]
            high=i[t-5:t].max()
            def spread(h):
                r=y[h,group]/y[t-1,group]
                return r.max()/r.min() if group else np.nan
            for q in range(t+1,t+5):
                boundary=54*(q-t)+46
                triggers=[i[t]<high<=i[q],y[t,j]<prev.min()<=y[q,j]<=prev.max(),
                          spread(t)>1 and spread(q)<spread(q-1),False]
                for k,ok in zip('ABCD',triggers):
                    if ok or v[t,j]<level<=v[q,j]:
                        due[k]=min(due[k],boundary)
        for k,r in due.items():
            assert sig[k+'anchor'][t-p.first,j]==r
    return {k:46 for k in 'ABCD'}


def verify197(p,sig):
    e=extended(p,sig)
    y=p.close[:,:,45]
    v=np.log(pd.DataFrame(y).div(p.market[:,45,3],axis=0))
    mid=v.shift().rolling(20).mean()
    for i,j in zip(*np.where(e)):
        due=56
        if p.close[i+1,j,1]<p.close[i+1,j,0]:
            level=mid.iat[i,j]
            h=next((h for h in range(1,5) if v.iat[i,j]<level<=v.iat[i+h,j]),None)
            due=54*h+46 if h else 278
        for k in 'ABCD':
            assert sig[k+'anchor'][i-p.first,j]==due
    def attempted(k,i,j,opening,q,cfg):
        a=p.close[i,j,50]
        if not np.isfinite(a):
            return False
        return dict(A=a>=y[i-1,j],B=a<=y[i,j],C=2*np.log(a/y[i,j])<= -sig['Cscale'][i-p.first,j],
                    D=False)[k]
    p.attempted=attempted
    return {k:46 for k in 'ABCD'}


def verify198(p,sig):
    entry=verify197(p,sig)
    y=p.close[:,:,45]
    from audit import amount,integer
    def pause(t):
        return (p.calendar[t+1]-p.calendar[t]).days>=3
    def sell(k,t,j,o,q,cfg,h):
        if k=='D':
            return False
        if k=='C':
            changes=np.delete(y[t]/y[t-1],j)
            n=np.isfinite(changes).sum()
            return n<12 or sum(changes>1)<=n/2
        e=p.close[t+h,j,50 if h==0 else 45]
        if k=='A' or not np.isfinite(e):
            return True
        a,b=amount(o,q,cfg.bp),amount(e,q,-cfg.bp)
        net=integer(b)-integer(b/2000)-integer(a)-integer(a/2000)
        return net<=sum(integer(a)*p.rf[t-p.first+n] for n in range(1,h+1))
    def expected(k,t,j,o,q,pay,cfg,bound):
        for h in range(5):
            if pause(t+h):
                if h and h*54+46<bound and sell(k,t,j,o,q,cfg,h):
                    return h*54+46
                break
        return bound
    p.attempted=lambda k,t,j,o,q,cfg: pause(t) and sell(k,t,j,o,q,cfg,0)
    p.expected=expected
    return entry
