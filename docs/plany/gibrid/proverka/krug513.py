"""Independent K516/K516A raw-RV hierarchy. No executor imports."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
from functools import lru_cache
import numpy as np
import pandas as pd

REPO=Path(__file__).resolve().parents[4]
ROOT=REPO/'docs/plany/gibrid'
OUT=ROOT/'proverka/early_513'
DATA=REPO/'data/regen/gl3v_gibrid'
PRICE=REPO.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
TICKERS=('AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR')
KEY=['ticker','date','tp','rv']
K=(5,22,63)
BASE='H152_P22'
MASS=22.
BAD=pd.Timestamp('2015-01-20')
EARLY_APPROVED=False
FINAL_APPROVED=False


def features(raw,query):
    """Fixed queries. Every peer uses its own latest 22 raw sessions < query date."""
    assert not raw.duplicated(['ticker','date']).any()
    dates=np.sort(query.date.unique());B=np.full((len(dates),17),np.nan);A=B.copy()
    for j,ticker in enumerate(TICKERS):
        p=raw.loc[raw.ticker.eq(ticker)].sort_values('date')
        pos=p.date.searchsorted(dates,side='left');valid=pos>=22
        if not valid.any():continue
        rows=np.flatnonzero(valid)
        values=p.rv.to_numpy(float)
        windows=np.lib.stride_tricks.sliding_window_view(values,22)[pos[rows]-22]
        ok=np.isfinite(windows).all(axis=1)&(windows>0).all(axis=1)
        if ticker=='IRAO':
            bad=p.date.eq(BAD).to_numpy(int)
            badwindow=np.lib.stride_tricks.sliding_window_view(bad,22)[pos[rows]-22].any(axis=1)
            ok &= ~badwindow
        ix=rows[ok];w=windows[ok]
        B[ix,j]=np.mean(w,axis=1)
        A[ix,j]=(np.mean(w[:,-5:],axis=1)>np.mean(w[:,:17],axis=1)).astype(float)
    datepos=pd.Index(dates).get_indexer(query.date)
    paperpos=pd.Index(TICKERS).get_indexer(query.ticker)
    assert (datepos>=0).all() and (paperpos>=0).all()
    ownB=B[datepos,paperpos];ownA=A[datepos,paperpos]
    peer=np.full(len(query),np.nan)
    for j,ticker in enumerate(TICKERS):
        q=np.flatnonzero(paperpos==j)
        others=np.delete(A[datepos[q]],j,axis=1)
        valid=np.isfinite(others).all(axis=1)
        peer[q[valid]]=(np.sum(others[valid],axis=1)>=9).astype(float)
    return query.assign(B=ownB,A=ownA,peer=peer)


def pairs(raw):
    raw=raw.sort_values(['ticker','date']).reset_index(drop=True)
    origin=features(raw,raw[['ticker','date']])
    out=[]
    for h in (1,5,22):
        p=origin.copy();p['h']=h
        p['tp']=raw.groupby('ticker',sort=False).date.shift(-h)
        p['rv']=raw.groupby('ticker',sort=False).rv.shift(-h)
        p['R']=p.rv/p.B
        # Keep zeros and the corporate-action row here; only fit excludes BAD.
        out.append(p)
    return pd.concat(out,ignore_index=True)


def states(p,k):
    if k==5:return np.where(np.isfinite(p.B),0.,np.nan)
    if k==22:return np.where(np.isfinite(p.B),p.A,np.nan)
    if k==63:return np.where(np.isfinite(p.B),p.peer,np.nan)
    raise ValueError(k)


def fit(p,cutoff,k):
    state=states(p,k)
    eligible=p.tp.lt(pd.Timestamp(cutoff)).to_numpy()&np.isfinite(state)&np.isfinite(p.R)&p.R.ge(0)
    eligible &= ~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    q=p.loc[eligible,['ticker','tp','h','R']].assign(state=state[eligible])
    global_centers={};h_centers={};personal={}
    for s in (0,1):
        z=q[q.state.eq(s)]
        bydate=z.groupby('tp').R.mean()
        g=(bydate.sum()+MASS)/(len(bydate)+MASS)
        global_centers[s]=float(g)
        for h in (1,5,22):
            x=z[z.h.eq(h)]
            hd=x.groupby('tp').R.mean()
            center=(hd.sum()+MASS*g)/(len(hd)+MASS)
            h_centers[s,h]=float(center)
            for ticker in TICKERS:
                one=x[x.ticker.eq(ticker)].groupby('tp').R.mean()
                personal[s,h,ticker]=float((one.sum()+MASS*center)/(len(one)+MASS))
    return dict(global_centers=global_centers,h_centers=h_centers,personal=personal,n=len(q),zeros=int(q.R.eq(0).sum()),max_tp=q.tp.max())


def predict(query,model,k):
    s=states(query,k);factor=np.full(len(query),np.nan)
    for i in np.flatnonzero(np.isfinite(s)):
        row=query.iloc[i]
        factor[i]=model['personal'][int(s[i]),int(row.h),row.ticker]
    return query.B.to_numpy()*factor


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED,'Synthetic tests and explicit permission required'
    p=pd.read_parquet(PRICE,columns=['ticker','date','rv'],filters=[('date','>=',pd.Timestamp('2014-01-01')),('date','<=',pd.Timestamp(end))])
    p=p[p.ticker.isin(TICKERS)].sort_values(['ticker','date']).reset_index(drop=True)
    assert p.date.le(end).all() and p.date.ge('2014-01-01').all() and p.ticker.nunique()==17
    assert not p.duplicated(['ticker','date']).any()
    return p


def loss(y,f):
    r=np.asarray(y,float)/np.asarray(f,float)
    return r-1-np.log(r)


def early():
    assert EARLY_APPROVED,'Only early authorized calculations'
    OUT.mkdir(exist_ok=True)
    rows=[];manifests=[];fitrows=[];coverage=[]
    for branch,train_end,validation_year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{validation_year}-12-31');p=pairs(raw)
        manifests.append(dict(branch=branch,n=len(raw),min_date=str(raw.date.min()),max_date=str(raw.date.max()),zeros=int(raw.rv.eq(0).sum()),sha256=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(validation_year),pd.Timestamp(f'{validation_year}-01-01'),pd.Timestamp(f'{validation_year}-12-31')))
        for block,start,end in blocks:
            for k in K:
                model=fit(p,start,k)
                fitrows.append(dict(branch=branch,block=block,k=k,n=model['n'],zeros=model['zeros'],max_tp=model['max_tp']))
                q=p.loc[p.date.between(start,end)&p.tp.between(start,end)].copy().reset_index(drop=True)
                q['V']=predict(q,model,k)
                for h in (1,5,22):
                    x=q.loc[q.h.eq(h)&np.isfinite(q.V)&q.V.gt(0)&np.isfinite(q.rv)&q.rv.ge(0)].copy()
                    zeros=int(x.rv.eq(0).sum());x=x[x.rv.gt(0)]
                    x['base_loss']=loss(x.rv,x.B);x['model_loss']=loss(x.rv,x.V)
                    coverage.append(dict(branch=branch,block=block,h=h,k=k,papers=x.ticker.nunique()))
                    base=x.groupby('ticker').base_loss.mean().mean();estimate=x.groupby('ticker').model_loss.mean().mean()
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(x),zeros=zeros,base=base,model=estimate,delta=estimate-base))
                print('EARLY',branch,block,k,model['n'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'INPUTS.csv',index=False)
    pd.DataFrame(fitrows).to_csv(OUT/'FITS.csv',index=False)
    pd.DataFrame(coverage).to_csv(OUT/'COVERAGE.csv',index=False)
    print('Independent early validation complete',len(rows),'rows',flush=True)


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)


def levels(raw,p,query,U,period):
    """Independent quarter fits, query-specific states, separate method fallbacks."""
    q=features(raw,query[['ticker','date']]).assign(h=query.h.to_numpy())
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1);ready=np.zeros((len(q),3),bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        for j,k in enumerate(K):
            model=fit(p,cutoff,k);v=predict(q.iloc[idx].reset_index(drop=True),model,k)
            valid=np.isfinite(v)&(v>0)
            X[idx[valid],j]=v[valid];ready[idx[valid],j]=True
    return X,ready


NUMERICAL=[]
def mixture(base,X,ready,j):
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    F=(base.C*(base.M*(.75*U+.25*X[:,j])+base.D)).to_numpy()
    F[~ready]=base[BASE].to_numpy()[~ready]
    beta=np.zeros_like(X)
    beta[ready,j]=.25*base.C.to_numpy()[ready]*base.M.to_numpy()[ready]
    B=np.log(F/base[BASE].to_numpy())
    return F,B,beta


@lru_cache(None)
def forecasts(period,h,n=513):
    assert FINAL_APPROVED and n==513
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H513_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=pd.read_parquet(DATA/f'krug_513/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[513]=rules
    previous.metrics.audit(513,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[513]=rules;previous.core.binding.retained_baseline(513);previous.metrics.old.rmse_comparison(513)
    for rule in rules:previous.metrics.old.benchmark_tables(513,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_513/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_513.csv',index=False)
    print('513 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
