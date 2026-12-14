"""K517 independent checker, no executor imports."""
import hashlib
from functools import lru_cache
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug513 as prior
from krug513 import ROOT,DATA,TICKERS,K,BAD,loss,load

OUT=ROOT/'proverka/early_514'
EARLY_APPROVED=False
FINAL_APPROVED=False


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    return prior.read_raw(end)


def features(raw,query):
    assert not raw.duplicated(['ticker','date']).any()
    dates=pd.DatetimeIndex(query.date.unique()).sort_values()
    cubes=np.full((len(dates),22,17),np.nan)
    calendar=np.zeros((len(dates),22,17),np.int64)
    for j,key in enumerate(TICKERS):
        p=raw.loc[raw.ticker.eq(key)].sort_values('date')
        stop=p.date.searchsorted(dates,side='left')
        ix=np.flatnonzero(stop>=22)
        windows=stop[ix,None]+np.arange(-22,0)
        values=p.rv.to_numpy(float).copy()
        if key=='IRAO':
            values[p.date.eq(BAD)]=np.nan
        cubes[ix,:,j]=values[windows]
        calendar[ix,:,j]=p.date.to_numpy('datetime64[ns]').view(np.int64)[windows]
    allowed=np.all(np.isfinite(cubes)&(cubes>0),axis=1)
    # Personal means use time-contiguous arrays and direct summation.
    values=np.ascontiguousarray(cubes.transpose((0,2,1)))
    B=np.where(allowed,values.mean(axis=2),np.nan)
    rho=np.clip(B**2/np.where(allowed,np.mean(values**2,axis=2),np.nan),1/22,1.)
    valid=allowed.all(axis=1)&(calendar==calendar[:,:,:1]).all(axis=(1,2))
    S=np.full(len(dates),np.nan)
    market=np.mean(cubes[valid]/B[valid,None,:],axis=2)
    S[valid]=np.median(market,axis=1)>1
    j=pd.Index(TICKERS).get_indexer(query.ticker)
    i=dates.get_indexer(query.date)
    assert (j>=0).all() and (i>=0).all()
    return query.assign(B=B[i,j],rho=rho[i,j],S=S[i])


def pairs(raw):
    base=prior.pairs(raw)
    q=features(raw,base[['ticker','date']])
    np.testing.assert_allclose(base.B,q.B,rtol=1e-14,atol=0,equal_nan=True)
    return base.assign(S=q.S,rho=q.rho)


def fit(p,cutoff):
    model=prior.fit(p,cutoff,5)
    valid=p.tp.lt(cutoff)&np.isfinite(p.R)&p.R.ge(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    x=p.loc[valid].sort_values('tp')
    assert not x.duplicated(['ticker','h','date']).any()
    assert len(x)==model['n']
    a={(h,t):z for (state,h,t),z in model['personal'].items() if state==0}
    b={}
    for (h,t),v in a.items():
        c=model['h_centers'][0,h]
        vals=x.R.loc[x.h.eq(h)&x.ticker.eq(t)].to_numpy()
        n=len(vals)//2
        trust=0.
        if n:
            l,r=[(z.sum()+22*c)/(len(z)+22) for z in (vals[:n],vals[n:])]
            trust=min(l,r)/max(l,r)
        b[h,t]=c+trust*(v-c)
    sums={h:sum(a[h,t] for t in TICKERS) for h in (1,5,22)}
    g=x.groupby(['h','S','date']).R.agg(['size','sum'])
    complete=g.loc[g['size'].eq(17),'sum']
    totals={key:(val.sum()+22*17)/(len(val)+22) for key,val in complete.groupby(level=[0,1])}
    return dict(model,a=a,b=b,total=sums,G=totals,complete=len(complete))


def predict(q,model,U=None):
    keys=list(zip(q.h,q.ticker))
    a=np.array([model['a'][idx] for idx in keys])
    b=np.array([model['b'][idx] for idx in keys])
    ratio=np.array([np.sqrt(model['G'].get((h,s),model['total'][h])/model['total'][h])
                    for h,s in zip(q.h,q.S)])
    B=q.B.to_numpy()
    V=B*a
    if U is None:
        U=B
    return np.column_stack((U+q.rho.to_numpy()*(V-U),B*b,V*ratio)),V


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];manifests=[];fitrows=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        manifests.append(dict(branch=branch,n=len(raw),min_date=str(raw.date.min()),max_date=str(raw.date.max()),
                              sha256=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            fitrows.append(dict(branch=branch,block=block,n=model['n'],zeros=model['zeros'],max_tp=model['max_tp'],complete=model['complete']))
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)].copy()
            X,V=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                for h in (1,5,22):
                    x=q.loc[q.h.eq(h)&q.rv.gt(0)]
                    assert (x.estimate>0).all()
                    def score(name):
                        return x.assign(loss=loss(x.rv,x[name])).groupby('ticker').loss.mean().mean()
                    base=score('B');estimate=score('estimate')
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(x),names=x.ticker.nunique(),
                                     zeros=int((q.h.eq(h)&q.rv.eq(0)).sum()),base=base,model=estimate,
                                     delta=estimate-base,control=score('V')))
            print('EARLY',branch,block,model['n'],flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(manifests).to_csv(OUT/'INPUTS.csv',index=False)
    pd.DataFrame(fitrows).to_csv(OUT/'FITS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_514/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_514/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=features(raw,query[['ticker','date','h']])
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_=predict(q.iloc[idx],registered_model(period,cutoff),U[idx])
        ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(axis=1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx])
        ready[idx]=ok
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
def forecasts(period,h,n=514):
    assert FINAL_APPROVED and n==514
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H514_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=pd.read_parquet(DATA/f'krug_514/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_514/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[514]=rules
    previous.metrics.audit(514,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[514]=rules;previous.core.binding.retained_baseline(514);previous.metrics.old.rmse_comparison(514)
    for rule in rules:previous.metrics.old.benchmark_tables(514,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_514/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_514.csv',index=False)
    print('514 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
