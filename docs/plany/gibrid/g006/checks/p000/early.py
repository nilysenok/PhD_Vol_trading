"""Независимые алгоритмы ранних профилей P000. Без импорта профиля."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
G=HERE.parents[1]
ROOT=G.parents[3]
CARD=G/'personal'
BOUNDS={'A':('2014-01-01','2016-01-01'),'B':('2016-01-01','2017-01-01'),
        'C':('2014-01-01','2018-01-01'),'D':('2018-01-01','2019-01-01')}
TICKERS=tuple('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())


def cut(a,block,key='date'):
    lo,hi=BOUNDS[block]
    return a.loc[a[key].ge(lo)&a[key].lt(hi)].sort_values(key).reset_index(drop=True)


def indices(n,rng):
    if n<22:
        return np.arange(n)[None,:]
    rows=[np.arange(n)]
    for _ in range(499):
        start=rng.integers(n-21,size=(n+21)//22)
        rows.append(np.concatenate([np.arange(i,i+22) for i in start])[:n])
    return np.array(rows)


def shift(y,k):
    z=np.full(len(y),np.nan)
    z[k:]=np.asarray(y)[:-k]
    return z


def log(y):
    z=np.asarray(y,dtype=float)
    return np.log(np.where(np.isfinite(z)&(z>0),z,np.nan))


def market(p,names=TICKERS):
    data=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=names).sort_index()
    a=log(data)
    valid=np.isfinite(a).all(axis=1)
    return data.index[valid],a[valid]


def other(a,i):
    return np.median(np.delete(a,i,axis=1),axis=1)


def fit(x,y,idx):
    x,y=np.asarray(x,float)[idx],np.asarray(y,float)[idx]
    ok=np.isfinite(x)&np.isfinite(y)
    n=ok.sum(axis=1)
    def center(t):
        m=np.where(ok,t,0.).sum(axis=1)/np.maximum(n,1)
        return np.where(ok,t-m[:,None],0.),m
    xc,xm=center(x)
    yc,ym=center(y)
    def spread(t):
        return (np.where(ok,t,-np.inf).max(axis=1)>np.where(ok,t,np.inf).min(axis=1)) if t.shape[1] else n>0
    xx,xy,yy=[np.einsum('ij,ij->i',u,v) for u,v in [(xc,xc),(xc,yc),(yc,yc)]]
    b=xy/np.where((n>=126)&spread(x),xx,np.nan)
    a=ym-b*xm
    r=xy/np.where((n>=126)&spread(x)&spread(y),np.sqrt(xx*yy),np.nan)
    half=np.log(.5)/np.log(np.where((b>0)&(b<1),b,np.nan))
    return n,a,b,r,half


def point(x,idx,method):
    v=np.asarray(x,float)[idx]
    n=np.isfinite(v).sum(axis=1)
    out=np.full(len(idx),np.nan)
    t=v[n>=22]
    if len(t):
        if method=='mean':
            est=np.nanmean(t,axis=1)
        elif method=='median':
            est=np.nanmedian(t,axis=1)
        elif method=='iqr':
            est=np.diff(np.nanquantile(t,[.25,.75],axis=1),axis=0)[0]
        elif method=='mad':
            est=np.nanmedian(np.abs(t-np.nanmedian(t,axis=1)[:,None]),axis=1)
        else:
            raise ValueError(method)
        out[n>=22]=est
    return n,out


def stats(n,est):
    sample=est[1:][np.isfinite(est[1:])]
    valid=len(sample)
    lo,hi=np.percentile(sample,[2.5,97.5],method='linear') if valid>=250 else (np.nan,np.nan)
    return int(n[0]),est[0],valid,lo,hi


def candles(b):
    times=b.timestamp
    if times.duplicated().any():
        raise ValueError('Повторы меток')
    b=b.set_index('timestamp').sort_index()
    b=b.between_time('10:00','18:20')
    rows=[]
    for day,t in b.groupby(b.index.normalize()):
        a=t[['open','close','high','low','volume']].to_numpy(dtype=float)
        o,c,h,l,v=a.T
        good=(np.isfinite(a).all(axis=1)&(l>0)&(v>=0)&(l<=np.minimum(o,c))&(h>=np.maximum(o,c)))
        if not good.all() or len(a)<24:
            continue
        u=c*v
        r=np.log(c/o)
        shares=[]
        for start in [600,1050]:
            grid=day+pd.to_timedelta(start+np.arange(6)*10,unit='min')
            pos=t.index.get_indexer(grid)
            for x in [u,r*r]:
                shares.append(x[pos].sum()/x.sum() if pos.min()>=0 and x.sum()>0 else np.nan)
        rows.append([day,len(t),sum((u/u.sum())**2) if u.sum()>0 else np.nan,*shares,r.sum(),np.log(c[-1]/o[0])])
    return pd.DataFrame(rows,columns=['date','bars','hhi','open_u','open_r','close_u','close_r','sum_r','raw_r'])


def day_panel(raw):
    t=raw.set_index('timestamp').sort_index().between_time('10:00','18:20')
    assert t.index.is_unique
    day=t.index.normalize()
    stamp=t.index.hour*60+t.index.minute
    assert (stamp%10==0).all() and (t.index==t.index.floor('min')).all()
    finite=np.isfinite(t[['open','close','high','low','volume']]).all(axis=1)
    valid=finite & (t.low>0) & (t.volume>=0) & (t.low<=t[['open','close']].min(axis=1)) & (t.high>=t[['open','close']].max(axis=1))
    agg=valid.groupby(day).agg(['all','size'])
    pass_day=agg.index[agg['all'] & agg['size'].ge(24)]
    t=t.loc[day.isin(pass_day)]
    day=t.index.normalize()
    stamp=t.index.hour*60+t.index.minute
    u=t.volume.astype(float)*t.close
    r=np.log(t.close/t.open)
    U=u.groupby(day).sum()
    R=(r*r).groupby(day).sum()
    row=pd.DataFrame(index=pass_day)
    row['bars']=agg['size']
    row['hhi']=(u*u).groupby(day).sum()/U.where(U>0)**2
    for name,start in [('open',600),('close',1050)]:
        window=(stamp>=start)&(stamp<start+60)
        for label,x,y in [('u',u,U),('r',r*r,R)]:
            row[name+'_'+label]=x.where(window).groupby(day).sum(min_count=6)/y.where(y>0)
    row['sum_r']=r.groupby(day).sum()
    row['raw_r']=np.log(t.close.groupby(day).last()/t.open.groupby(day).first())
    return row.rename_axis('date').reset_index()
