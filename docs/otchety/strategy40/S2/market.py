"""Approved K12 development benchmark. No filling across stock/index holidays."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from k12dev import BARS, END, GRID, UPPER, WARMUP, sha, M, past

INDEX = BARS.with_name('indeks_10m.parquet')
DIGEST = '8a98bf3fb1758a074dc7cea399c610b250ba56c4f9b828ddf5990ca97fb73661'


def index(p):
    assert INDEX.resolve(strict=True)==INDEX and sha(INDEX)==DIGEST
    f=pq.read_table(INDEX,columns=['datetime','open','high','low','close','sessiya','ticker'],
                    filters=[('datetime','>=',pd.Timestamp(WARMUP).to_pydatetime()),
                             ('datetime','<',pd.Timestamp(UPPER).to_pydatetime())]).to_pandas()
    t=f.datetime
    assert len(f)==102873 and t.is_unique and t.dt.tz is None
    assert t.max().date().isoformat()==END and t.eq(t.dt.floor('10min')).all()
    assert f.ticker.nunique()==1
    x=f[['open','high','low','close']].to_numpy(float)
    ok=np.isfinite(x).all(1)&(x>0).all(1)&(x.max(1)==x[:,1])&(x.min(1)==x[:,2])
    d=p.calendar.get_indexer(t.dt.normalize())
    k=pd.Index(GRID).get_indexer(t.dt.hour*60+t.dt.minute)
    good=(k>=0)&(d>=0)&ok&f.sessiya.eq('osnovnaya').to_numpy()
    a=np.full((len(p.calendar),len(GRID),4),np.nan)
    a[d[good],k[good],:]=x[good]
    p.market=a
    p.index_invalid=int((~ok).sum())


def others(x, valid, minimum=12):
    result=np.full_like(x,np.nan)
    for j in range(M):
        use=valid.copy()
        use[:,j]=False
        rows=use.sum(axis=1)>=minimum
        result[rows,j]=np.nanmedian(np.where(use[rows],x[rows],np.nan),axis=1)
    return result


def changes(p):
    ok=p.present[:,:,1:4].all(2) & np.isfinite(p.market[:,1:4,0]).all(1)[:,None]
    x,y=[np.log(p.close[:,:,k+1]/p.open[:,:,k]) for k in (2,1)]
    m,n=[np.log(p.market[:,k+1,3]/p.market[:,k,0])[:,None] for k in (2,1)]
    return x,y,m,n,ok


def residuals(p, scores, ok, long_mask, entry=4, end=10):
    from book import Rule
    valid=ok & np.logical_and.reduce([np.isfinite(v) for v in scores.values()])
    x={k:np.where(valid,v,np.nan) for k,v in scores.items()}
    sd={k:past(v,60,120,mad=True) for k,v in x.items()}
    common=valid & np.logical_and.reduce([s>0 for s in sd.values()])
    out={}
    c=p.close[:,:,entry-1]
    for k,v in x.items():
        event=common & long_mask & (v < -2*sd[k])
        out[k]=Rule(c/np.exp(v),v,sd[k],event,event,np.full_like(c,np.inf),c,entry,end)
    return out
