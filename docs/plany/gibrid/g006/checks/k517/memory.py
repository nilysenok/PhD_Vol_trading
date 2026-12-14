"""Независимая К520. Направленные личные пары, прямой пересчёт удаления кварталов."""
import numpy as np
import pandas as pd
import registered
from krug513 import TICKERS,K,BAD

H=(1,5,22)


def features(raw,query):
    assert not raw.duplicated(['ticker','date']).any()
    assert query.ticker.isin(TICKERS).all()
    B=np.full(len(query),np.nan)
    X=B.copy()
    for name,i in query.groupby('ticker',sort=False).indices.items():
        p=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=p.date.searchsorted(query.iloc[i].date,side='left')
        rows=i[stop>=22]
        ix=stop[stop>=22,None]+np.arange(-22,0)
        data=p.rv.to_numpy(float).copy()
        if name=='IRAO':
            data[p.date.eq(BAD)]=np.nan
        w=data[ix]
        good=np.isfinite(w).all(axis=1)&(w>0).all(axis=1)
        B[rows[good]]=w[good].mean(axis=1)
        X[rows[good]]=np.log(w[good,-1])
    return query.assign(B=B,X=X,x=X-np.log(B))


def pairs(raw):
    base=raw.sort_values(['ticker','date']).reset_index(drop=True)
    origins=features(base,base[['ticker','date']])
    out=[]
    for _,ix in base.groupby('ticker',sort=False).indices.items():
        for h in (0,)+H:
            if len(ix)<=h:
                continue
            later=base.iloc[ix[h:]]
            out.append(origins.iloc[ix[:len(ix)-h]].assign(h=h,tp=later.date.to_numpy(),rv=later.rv.to_numpy()))
    return pd.concat(out,ignore_index=True)


def moment(x,y):
    if len(x)<2 or min(np.ptp(x),np.ptp(y))<1e-12:
        return None
    dx=x-x[0]
    dy=y-y[0]
    dx-=dx.mean()
    dy-=dy.mean()
    cross=np.sum(dx*dy)
    scale=np.sqrt(np.sum(dx*dx)*np.sum(dy*dy))
    return cross,scale


def shrink(m,n,c):
    if m is None:
        return c
    r=min(1.,max(-1.,m[0]/m[1]))
    return (n*r+22*c)/(n+22)


def stability(x,y,quarters,d,c):
    keys=np.unique(quarters)
    J=len(keys)
    if J<3 or moment(x,y) is None:
        return J,0.
    views=[]
    for key in keys:
        use=quarters!=key
        m=moment(x[use],y[use])
        if m is None:
            return J,0.
        views.append(shrink(m,use.sum(),c))
    error=(J-1)*np.var(views,ddof=0)
    signal=(d-c)**2
    return J,signal/(signal+error) if signal+error else 0.


def fit(p,cutoff):
    v=p.loc[p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)
            &~(p.ticker.eq('IRAO')&p.tp.eq(BAD))].copy()
    assert not v.duplicated(['ticker','h','tp']).any()
    assert v.tp.lt(cutoff).all()
    v['q']=v.tp.dt.to_period('Q').astype('int64')
    result={'n':len(v),'zeros':int(v.rv.eq(0).sum()),'max_tp':v.tp.max(),'stats':{},'parameters':{}}
    ar={}
    for h in (0,)+H:
        q=v.loc[v.h.eq(h)]
        series={}
        total=den=0.
        for name in TICKERS:
            sub=q[q.ticker==name]
            pos=sub.rv.gt(0)
            x=sub.X.to_numpy()[pos]
            y=np.log(sub.rv.to_numpy()[pos])
            m=moment(x,y)
            if m is not None:
                total+=m[0]
                den+=m[1]
            series[name]=(x,y,sub.q.to_numpy()[pos],m,sub)
        c=min(1.,max(-1.,total/den)) if den else 0.
        sums=np.zeros((17,4))
        coeff=np.zeros_like(sums)
        count=np.zeros(17)
        for j,(name,(x,y,quarters,m,sub)) in enumerate(series.items()):
            d=shrink(m,len(x),c)
            if h==0:
                ar[name]=d
                continue
            J,trust=stability(x,y,quarters,d,c)
            coeff[j,:3]=[ar[name]**(h+1),d,c+trust*(d-c)]
            multiplier=np.exp(sub.x.to_numpy()[:,None]*coeff[j])
            ratios=(sub.rv.to_numpy()/sub.B.to_numpy())[:,None]/multiplier
            sums[j]=ratios.sum(axis=0)
            count[j]=len(sub)
            result['stats'][name,h]=dict(n=len(x),J=J,c=c,trust=trust)
        if h:
            parent=(sums.sum(axis=0)+22)/(count.sum()+22)
            scales=(sums+22*parent)/(count[:,None]+22)
            for i,name in enumerate(TICKERS):
                result['parameters'][name,h]=coeff[i],scales[i]
    return result


def predict(q,model,U=None):
    vals=np.empty((len(q),4))
    for key,rows in q.groupby(['ticker','h'],sort=False).indices.items():
        beta,a=model['parameters'][key]
        vals[rows]=q.B.to_numpy()[rows,None]*a*np.exp(q.x.to_numpy()[rows,None]*beta)
    return vals[:,:3],vals[:,3]
