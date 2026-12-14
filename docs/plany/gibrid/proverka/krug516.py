"""Independent K519 causal-memory expert advantage. No executor imports."""
from pathlib import Path
import importlib.util
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd

def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

basis=load('krug513')
ROOT,DATA,PRICE,TICKERS,KEY=basis.ROOT,basis.DATA,basis.PRICE,basis.TICKERS,basis.KEY
OUT=ROOT/'proverka/early_516'
K=(5,22,63)
EARLY_APPROVED=False
FINAL_APPROVED=False


def features(raw,query):
    p=basis.features(raw,query)
    short=np.full(len(p),np.nan)
    for ticker,ix in p.groupby('ticker',sort=False).indices.items():
        r=raw.loc[raw.ticker.eq(ticker)].sort_values('date')
        pos=r.date.searchsorted(p.iloc[ix].date,side='left')
        valid=(pos>=5)&np.isfinite(p.B.iloc[ix].to_numpy())
        rows=np.asarray(ix)[valid]
        if len(rows):
            windows=np.lib.stride_tricks.sliding_window_view(r.rv.to_numpy(float),5)
            short[rows]=np.mean(windows[pos[valid]-5],axis=1)
    p['A']=short;p['W']=p.peer
    p['g']=np.log1p((p.A-p.B)/p.B)
    p['u']=(p.B-p.A)/p.A
    p['BA']=p.B/p.A
    p['sign']=np.sign(p.A-p.B)
    return p


def pairs(raw):
    raw=raw.sort_values(['ticker','date']).reset_index(drop=True)
    origin=features(raw,raw[['ticker','date']]);frames=[]
    for h in (1,5,22):
        p=origin.copy();p['h']=h
        p['tp']=raw.groupby('ticker',sort=False).date.shift(-h)
        p['rv']=raw.groupby('ticker',sort=False).rv.shift(-h)
        p['r']=p.rv/p.B
        p['advantage']=-p.r*p.u-p.g
        frames.append(p)
    return pd.concat(frames,ignore_index=True)


def shrink(x,parent):
    x=np.asarray(x,float)
    if not len(x):return float(parent)
    return float((np.sum(x)+22*parent)/(len(x)+22))


def derivative(w,r,u,BA,parent):
    q=(1-w)+w*BA
    return float(np.sum(u*(r-1/q))+22*(w-parent))


def optimal(r,u,BA,parent):
    r,u,BA=[np.asarray(x,float) for x in (r,u,BA)]
    assert r.shape==u.shape==BA.shape and np.isfinite(r).all() and (r>=0).all() and np.isfinite(u).all() and np.isfinite(BA).all() and (BA>0).all() and 0<=parent<=1
    if not len(r):return float(parent)
    if derivative(0.,r,u,BA,parent)>=0:return 0.
    if derivative(1.,r,u,BA,parent)<=0:return 1.
    lo,hi=0.,1.
    for _ in range(54):
        mid=(lo+hi)/2
        if derivative(mid,r,u,BA,parent)>0:hi=mid
        else:lo=mid
    return (lo+hi)/2


def stats(d,parent=None):
    d=np.asarray(d,float)
    defaults=(0.,.5,.5,0.,0.) if parent is None else parent
    positive=d>0;negative=d<0
    return (shrink(d,defaults[0]),shrink(positive.astype(float),defaults[1]),shrink(negative.astype(float),defaults[2]),shrink(d[positive],defaults[3]),shrink(-d[negative],defaults[4]))


def fit(p,cutoff):
    eligible=p.tp.lt(pd.Timestamp(cutoff))&np.isfinite(p.B)&np.isfinite(p.A)&np.isfinite(p.W)&np.isfinite(p.r)&p.r.ge(0)
    eligible &= ~(p.ticker.eq('IRAO')&p.tp.eq(basis.BAD))
    q=p.loc[eligible].copy();models={};globals={}
    for h in (1,5,22):
        for sign in (-1,0,1):
            for W in (0,1):
                z=q.loc[q.h.eq(h)&q.sign.eq(sign)&q.W.eq(W)]
                s=stats(z.advantage.to_numpy());w=optimal(z.r.to_numpy(),z.u.to_numpy(),z.BA.to_numpy(),0.)
                globals[h,sign,W]=(s,w)
                for ticker in TICKERS:
                    x=z.loc[z.ticker.eq(ticker)]
                    own=stats(x.advantage.to_numpy(),s)
                    root=optimal(x.r.to_numpy(),x.u.to_numpy(),x.BA.to_numpy(),w)
                    models[h,sign,W,ticker]=np.array([float(own[0]>0),float(own[1]*own[3]>own[2]*own[4]),root])
    return dict(models=models,globals=globals,n=len(q),zeros=int(q.r.eq(0).sum()),max_tp=q.tp.max())


def predict(query,model):
    weight=np.zeros((len(query),3))
    for i in np.flatnonzero(np.isfinite(query.B)&np.isfinite(query.W)&np.isfinite(query.A)&query.A.ne(query.B)):
        x=query.iloc[i]
        weight[i]=model['models'][int(x.h),int(x.sign),int(x.W),x.ticker]
    value=np.repeat(query.B.to_numpy()[:,None],3,axis=1)
    for j in (0,1):value[:,j]=np.where(weight[:,j]>0,query.A,query.B)
    value[:,2]=query.B.to_numpy()/(1+weight[:,2]*query.u.to_numpy())
    return value,weight


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED,'Synthetic tests and explicit permission required'
    p=pd.read_parquet(PRICE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))])
    p=p[p.ticker.isin(TICKERS)].sort_values(['ticker','date']).reset_index(drop=True)
    assert not p.duplicated(['ticker','date']).any() and p.date.le(end).all() and p.ticker.nunique()==17
    return p


def early():
    assert EARLY_APPROVED,'Only authorized early calculations'
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];manifest=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        manifest.append(dict(branch=branch,n=len(raw),min_date=str(raw.date.min()),max_date=str(raw.date.max()),zeros=int(raw.rv.eq(0).sum()),sha256=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fit(p,start)
            x=p.loc[p.date.between(start,end)&p.tp.between(start,end)].copy().reset_index(drop=True)
            V,weight=predict(x,model)
            for j,k in enumerate(K):
                for h in (1,5,22):
                    valid=x.h.eq(h)&np.isfinite(x.B)&np.isfinite(x.rv)&x.rv.ge(0)&np.isfinite(V[:,j])
                    zeros=int((valid&x.rv.eq(0)).sum());indices=np.flatnonzero(valid&x.rv.gt(0));q=x.iloc[indices].copy()
                    q['lb']=basis.loss(q.rv,q.B);q['la']=basis.loss(q.rv,q.A);q['lv']=basis.loss(q.rv,V[indices,j])
                    means=q.groupby('ticker')[['lb','la','lv']].mean().mean()
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),zeros=zeros,base=means.lb,model=means.lv,delta=means.lv-means.lb,names=q.ticker.nunique(),control=means.la))
                    if block==str(year):
                        gain=q.lb-q.lv
                        z=pd.DataFrame(dict(ticker=q.ticker,weight=weight[indices,j],gain=gain,positive=np.maximum(gain,0),negative=np.maximum(-gain,0),oracle=np.maximum(q.lb-q.la,0)))
                        d=z.groupby('ticker').mean(numeric_only=True).mean()
                        diagnostics.append(dict(branch=branch,h=h,k=k,**d.to_dict()))
            print('EARLY',branch,block,model['n'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(manifest).to_csv(OUT/'INPUTS.csv',index=False)
    print('Independent early validation complete',len(rows),'rows',flush=True)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)


@lru_cache(None)
def final_model(period,cutoff):
    assert FINAL_APPROVED
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period,model_loader=None):
    q=features(raw,query[['ticker','date']]).assign(h=query.h.to_numpy())
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1);ready=np.zeros((len(q),3),bool);weights=np.zeros_like(X)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter));cutoff=frozen if quarter==initial else quarter.start_time
        model=fit(p,cutoff) if model_loader is None else model_loader(cutoff)
        v,w=predict(q.iloc[idx].reset_index(drop=True),model)
        for j in range(3):
            valid=np.isfinite(v[:,j])&(v[:,j]>0)
            X[idx[valid],j]=v[valid,j];ready[idx[valid],j]=True;weights[idx[valid],j]=w[valid,j]
    return X,ready,weights


NUMERICAL=[]
@lru_cache(None)
def forecasts(period,h,n=516):
    assert FINAL_APPROVED and n==516
    base=previous.source.stream(period,h)
    raw,p=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready,weights=levels(raw,p,base.assign(h=h),U,period,model_loader=lambda cutoff:final_model(period,cutoff))
    out={}
    for j,k in enumerate(K):
        name=f'H516_P{k}';q=base.copy();F,B,beta=basis.mixture(base,X,ready[:,j],j)
        q[['x1','x2','x3']]=X;q[['b1','b2','b3']]=beta;q['B']=B;q[name]=F
        saved=pd.read_parquet(DATA/f'krug_516/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(q[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[basis.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(q),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[f'P{k}']=q
    return out


def audit_final():
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[516]=rules
    previous.metrics.audit(516,predict=forecasts,rules=rules,extra_columns=(basis.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[516]=rules;previous.core.binding.retained_baseline(516);previous.metrics.old.rmse_comparison(516)
    for rule in rules:previous.metrics.old.benchmark_tables(516,rule)
    rows=[]
    for h in (1,5,22):
        q=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(q[f'x{j}']).mean()),mean_abs=float(abs(q[f'x{j}']*q[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_516/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_516.csv',index=False)
    print('516 CHANNELS PASS; separate B/W fallback verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
