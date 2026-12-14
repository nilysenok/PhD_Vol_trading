"""Independent K515 verification. Previous auditors supply protected inputs and DM."""
from pathlib import Path
from functools import lru_cache
import sys
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug507 as prev
import krugi375_377 as bars
from krug507 import BASE, DATA, ROOT, core, metrics, source

RULES=('P5','P22','P63')
metrics.old.RULES[512]=RULES
APPROVED=False
MANIFEST=[]
NUMERICAL=[]


def gate():
    assert APPROVED and (ROOT/'krug_512/REZ.csv').is_file()


def shares(r,t):
    # r contains only common bars, t is minutes since midnight.
    r=np.asarray(r,float)
    t=np.asarray(t,int)
    assert r.shape==(len(t),17) and len(t)>=24 and np.isfinite(r).all()
    assert np.isin(t,np.arange(600,1101,10)).all() and (np.diff(t)>0).all()
    energy=np.sum(r*r,axis=0)
    if np.any(energy==0):
        return None
    m=np.stack([np.delete(r,j,axis=1).mean(axis=1) for j in range(17)],axis=1)
    def inner(a,b):
        return np.einsum('ij,ij->j',a,b)
    def ratio(a,b):
        return np.divide(a,b,out=np.zeros_like(a),where=b!=0)
    def projection(direction):
        return np.clip(ratio(inner(r,direction)**2,energy*inner(direction,direction)),0.,1.)
    s=projection(m)
    e=projection(m*(t[:,None]<850))
    late=projection(m*(t[:,None]>=850))
    # No wrap-around. Full session lookup naturally masks gaps.
    table=np.zeros((52,17))
    index=(t-600)//10
    table[index+1]=m
    q=table[index]
    v=q-m*ratio(inner(m,q),inner(m,m))
    k=np.minimum(1-s,projection(v))
    k[inner(v,v)<=1e-12*inner(q,q)]=0
    assert (e+late<=1+1e-12).all() and (e+late>=s-1e-12).all()
    return np.stack((s,e,late,k),axis=1)


def daily(raw):
    assert np.isfinite(raw.r).all() and not raw.duplicated(['timestamp','ticker']).any()
    grid=raw.pivot(index='timestamp',columns='ticker',values='r').reindex(columns=list(bars.bars.TICKERS))
    stamps=grid.index
    assert np.isin((stamps-stamps.normalize()).total_seconds(),np.arange(600,1101,10)*60).all()
    grid=grid.dropna().sort_index()
    result=[]
    for date,block in grid.groupby(grid.index.normalize()):
        if len(block)<24:
            continue
        x=shares(block.to_numpy(),block.index.hour*60+block.index.minute)
        if x is None:
            continue
        p=pd.DataFrame(x,columns=['s','e','l','k'])
        p['date']=date
        p['ticker']=bars.bars.TICKERS
        result.append(p)
    return pd.concat(result,ignore_index=True) if result else pd.DataFrame(columns=['ticker','date','s','e','l','k'])


def levels(history,query,U,h):
    assert not history.duplicated(['ticker','date']).any() and h in (1,5,22)
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros(len(query),bool)
    observed=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]')
    ages=np.arange(251,-1,-1)+0.5
    w=1/(ages**0.6*(ages+h))
    w/=w.sum()
    z=w*w/np.sum(w*w)
    for ticker,ix in query.groupby('ticker',sort=False).indices.items():
        p=history.loc[history.ticker.eq(ticker)&np.isfinite(history.rv)&history.rv.gt(0)].sort_values('date')
        if len(p)<252:
            continue
        ends=p.date.searchsorted(query.iloc[ix].date,side='left')
        keep=ends>=252
        rows=ix[keep]
        first=ends[keep]-252
        y=p.rv.to_numpy()
        def window(a,weights):
            return np.correlate(a,weights,'valid')[first]
        for j,col in enumerate(('e','l','k')):
            u=p[col].to_numpy()
            assert np.isfinite(u).all() and ((0<=u)&(u<=1)).all()
            X[rows,j]=window(y*u,w if not j else z)+window(y*(1-u),np.full(252,1/252) if not j else w)
        ready[rows]=True
        observed[rows]=p.date.to_numpy()[ends[keep]-1]
    assert (observed[ready]<query.date.to_numpy()[ready]).all()
    assert np.isfinite(X).all() and (X>0).all()
    return X,ready,observed


@lru_cache(None)
def history(period):
    gate()
    parts=daily(bars.raw(period))
    end=pd.Timestamp(prev.ENDS[period])
    rv=pd.read_parquet(prev.labels.LABEL_PATH,columns=['ticker','date','rv'],
                       filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',end)])
    assert rv.date.between('2014-01-01',end).all() and rv.ticker.nunique()==17
    p=parts.merge(rv,on=['ticker','date'],how='left',validate='one_to_one')
    p=p.loc[np.isfinite(p.rv)&p.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
    def digest(tbl):
        return hashlib.sha256(pd.util.hash_pandas_object(tbl,index=False).to_numpy().tobytes()).hexdigest()
    MANIFEST.append(dict(period=period,rv_rows=len(rv),share_rows=len(parts),admitted=len(p),min_date=str(p.date.min()),
                         max_date=str(p.date.max()),sha256_rv=digest(rv),sha256_history=digest(p)))
    return p

@lru_cache(None)
def forecasts(period,h,n=512):
 gate();assert n==512;base=source.stream(period,h);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready,observed=levels(history(period),base,U,h);out={}
 for j,rule in enumerate(RULES):
  p=base.copy();F,B,beta=prev.prediction(base,X,ready,j);p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=observed;p[f'H512_{rule}']=F
  saved=pd.read_parquet(DATA/f'krug_512/H512_{rule}_{period}_h{h}.parquet')
  for col in ('x1','x2','x3','b1','b2','b3','B',f'H512_{rule}'):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
  if 'source_date' in saved:np.testing.assert_array_equal(observed,saved.source_date.to_numpy())
  if 'ready' in saved:np.testing.assert_array_equal(ready,saved.ready.to_numpy())
  np.testing.assert_array_equal(F[~ready],base[BASE].to_numpy()[~ready]);NUMERICAL.append(dict(period=period,h=h,rule=rule,rows=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_db=float(abs(beta-saved[['b1','b2','b3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[f'H512_{rule}']).max())));out[rule]=p
 return out

def channels():
 rows=[]
 for h in (1,5,22):
  p=forecasts('T2019',h)['P22']
  for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
 own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_512/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14);print('512 CHANNELS PASS',flush=True)

def audit():
 gate();metrics.audit(512,predict=forecasts,rules=RULES,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'));core.binding.RULES[512]=RULES;core.binding.retained_baseline(512);metrics.old.rmse_comparison(512)
 for rule in RULES:metrics.old.benchmark_tables(512,rule)
 channels();pd.DataFrame(MANIFEST).to_csv(ROOT/'proverka/INPUTS512_AUDIT.csv',index=False);pd.DataFrame(bars.MANIFEST).to_csv(ROOT/'proverka/BAR512_INPUT_AUDIT.csv',index=False);pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/ENERGY_NUMERICS_512.csv',index=False)
if __name__=='__main__':
 import argparse
 q=argparse.ArgumentParser();q.add_argument('--approved',action='store_true');args=q.parse_args();APPROVED=args.approved;audit()
