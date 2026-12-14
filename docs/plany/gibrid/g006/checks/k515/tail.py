"""К518. Независимая модель условного избытка, только по карточке."""
import numpy as np
import pandas as pd
import registered
from krug513 import TICKERS,K,BAD
import krug513 as control

H=(1,5,22)
CLASSES=['alone','joint','incomplete']
ALL=['R','Z','I']+CLASSES


def eligible(df):
    return (np.isfinite(df.R)&df.R.ge(0)&df.tp.notna()
            &~(df.ticker.eq('IRAO')&df.tp.eq(BAD)))


def histories(raw,p):
    events=p.loc[eligible(p)&p.R.gt(4)]
    clock={}
    for name in TICKERS:
        days=pd.DatetimeIndex(raw.date[raw.ticker==name]).sort_values()
        assert days.is_unique
        for h in H:
            hits=events.tp[(events.ticker==name)&(events.h==h)]
            times=days.get_indexer(hits)
            assert (times>=0).all()
            clock[name,h]=(days,np.sort(times))
    return clock


def age(query,clock):
    result=np.full(len(query),np.nan)
    for key,rows in query.groupby(['ticker','h'],sort=False).indices.items():
        days,hits=clock[key]
        now=days.searchsorted(query.iloc[rows].date,side='left')
        last=np.searchsorted(hits,now,side='left')-1
        good=last>=0
        result[rows[good]]=now[good]-hits[last[good]]-1
    assert np.all(np.isnan(result)|(result>=0))
    return result


def pairs(raw):
    p=control.pairs(raw)
    return p.assign(age=age(p,histories(raw,p)))


def features(raw,query,p):
    q=control.features(raw,query)
    return q.assign(age=age(q,histories(raw,p)))


def severity(x):
    daily=x.loc[x.I.eq(1)].groupby('tp').R.mean()-4
    if daily.empty:
        return 0.,0.,0.
    q=daily.groupby(daily.index.to_period('Q')).agg(['sum','size'])
    def combine(t):
        if t.empty:
            return 0.
        return np.sum(t['sum']/(1+t['size']))/np.sum(t['size']/(1+t['size']))
    star=combine(q)
    # Leave-one-quarter-out check without subtracting nearly equal aggregates.
    nums=(q['sum']/(1+q['size'])).to_numpy()
    den=(q['size']/(1+q['size'])).to_numpy()
    off=np.ones((len(q),len(q)))-np.eye(len(q))
    denoms=np.einsum('ij,j->i',off,den)
    numer=np.einsum('ij,j->i',off,nums)
    leave=np.divide(numer,denoms,out=np.zeros_like(numer),where=denoms>0)
    return daily.mean(),star,np.max(np.abs(leave-star))


def fit(p,cutoff):
    x=p.loc[eligible(p)&p.tp.lt(cutoff)].copy()
    assert not x.duplicated(['ticker','h','tp']).any()
    assert x.tp.lt(cutoff).all()
    x['Z']=x.R.clip(upper=4)
    x['I']=x.R.gt(4).astype(float)
    g=x.groupby(['h','tp']).I
    width=g.transform('size')
    count=g.transform('sum')
    assert width.le(17).all()
    x['incomplete']=x.I*(width<17)
    x['joint']=x.I*((width==17)&(count>1))
    x['alone']=x.I*((width==17)&(count==1))
    np.testing.assert_array_equal(x[CLASSES].sum(axis=1),x.I)
    def shrink(t,parent):
        s=t.groupby('tp')[ALL].mean()
        return (s.sum(axis=0).to_numpy()+22.*parent)/(len(s)+22.)
    center=shrink(x,np.array([1.,1.,0.,0.,0.,0.]))
    res=dict(n=len(x),zeros=int(x.R.eq(0).sum()),max_tp=x.tp.max(),coeff={},m={},complete=int((width.eq(17)).sum()//17))
    for h in H:
        v=x[x.h==h]
        res['m'][h]=severity(v)
        m=res['m'][h][0]
        sizes=[]
        for c in CLASSES:
            daily=v.loc[v[c].eq(1)].groupby('tp').R.mean()-4
            sizes.append(daily.mean() if len(daily) else m)
        mid=shrink(v,center)
        for t in TICKERS:
            z=v[v.ticker==t]
            r,cap,prob,*ps=shrink(z,mid)
            np.testing.assert_allclose(sum(ps),prob,rtol=1e-13,atol=1e-15)
            history=z[z.age.notna()]
            a=np.log1p(history.age.to_numpy())
            event=history.I.to_numpy()
            tp5=np.sum(np.array(ps)*sizes)
            res['coeff'][t,h]=(r,cap,prob,mid[2],a,event,tp5)
    return res


def predict(q,model,U=None,details=False):
    base=q.B.to_numpy()
    V=np.full(len(q),np.nan)
    X=np.full((len(q),3),np.nan)
    P=X.copy()
    M=X.copy()
    for (t,h),ix in q.groupby(['ticker','h'],sort=False).indices.items():
        r,cap,prob,c,a,event,tp5=model['coeff'][t,h]
        m,mstar,_=model['m'][h]
        ages=q.age.to_numpy()[ix]
        seen=np.isfinite(ages)
        d,inv=np.unique(ages[seen],return_inverse=True)
        post=np.full(len(ix),prob)
        if len(d):
            w=1/(1+np.abs(np.log1p(d[:,None])-a[None,:]))
            post[seen]=((np.einsum('ij,j->i',w,event)+22*c)/(w.sum(axis=1)+22))[inv]
        V[ix]=base[ix]*r
        P[ix]=prob
        P[ix,1]=post
        M[ix]=[tp5/prob if prob else m,m,mstar]
        X[ix]=base[ix,None]*(cap+P[ix]*M[ix])
    assert np.all((0<=P)&(P<=1))
    return (X,V,P,M) if details else (X,V)
