"""K534. Independent replay with previous K533 controls and inputs."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug530 as prior
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS

OUT=ROOT/'proverka/early_531'
EARLY_APPROVED=False
FINAL_APPROVED=False
COLS=['elapsed','hazard','dominance']


def spells(m):
    m=pd.Series(m,dtype=float)
    previous=m.shift().rolling(22,min_periods=22).median()
    known=m.notna()&previous.notna()
    active=known&m.gt(previous)
    duration=active.groupby((~active).cumsum()).cumsum().astype(int)
    # Seen transitions are stored on their endpoint. A censored predecessor adds no trial.
    trial=known&active.shift(fill_value=False)
    ended=trial&~active
    source_age=duration.shift(fill_value=0)
    ages=np.flatnonzero(active)
    n=trial.cumsum().to_numpy()[ages]
    e=ended.cumsum().to_numpy()[ages]
    p=(1.+e)/(2.+n)
    endpoints=pd.DataFrame(dict(age=source_age[trial],end=ended[trial]))
    lookup=pd.DataFrame(dict(age=duration[active]))
    history=pd.concat([endpoints.assign(order=0),lookup.assign(order=1)]).sort_index(kind='stable')
    history['trials']=history.order.eq(0).groupby(history.age).cumsum()
    history['exits']=history.end.eq(True).groupby(history.age).cumsum()
    stats=history.loc[history.order.eq(1)]
    hazard=np.zeros(len(m))
    hazard[ages]=(stats.exits.to_numpy()+22*p)/(stats.trials.to_numpy()+22)-p
    duration=duration.to_numpy()
    a=np.full((len(m),3),np.nan)
    a[known,0]=duration[known]/(1.+duration[known])
    a[known,1]=hazard[known]
    if len(m)>=22:
        window=np.lib.stride_tricks.sliding_window_view(m.to_numpy(),22)
        total=window.sum(axis=1)
        a[21:,2]=np.divide(window.max(axis=1),total,out=np.zeros_like(total),where=total!=0)
    return a


def enrich(raw):
    parts=np.empty((len(raw),3))
    for name,i in raw.groupby('ticker').indices.items():
        z=raw.iloc[i]
        assert z.date.is_monotonic_increasing and z.date.is_unique
        parts[i]=spells(z.P22.to_numpy())
    return raw.assign(**dict(zip(COLS,parts.T)))


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    result=prior.read_raw(end)
    refs=pd.read_csv(ROOT/'deep_530/sources.csv')
    refs=refs.loc[refs.end.eq(end)]
    own=pd.DataFrame(BARS)
    cols=['end','ticker']
    pd.testing.assert_frame_equal(own[own.end.eq(end)].set_index(cols).sort_index(),
                                  refs.set_index(cols).sort_index(),check_exact=True)
    return enrich(result)


def attach(raw,query):
    result=prior.attach(raw,query)
    data=np.full((len(query),3),np.nan)
    for name,i in query.groupby('ticker').indices.items():
        z=raw[raw.ticker.eq(name)]
        stop=z.date.searchsorted(query.iloc[i].date,side='left')
        take=stop>0
        data[i[take]]=z[COLS].to_numpy()[stop[take]-1]
    result[COLS]=data
    return result


def estimate(w,s,y):
    mask=np.isfinite(w).all(axis=1)&np.isfinite(s)
    if not mask.any():return np.zeros(7)
    a=w[mask]
    b=s[mask]
    means=a.mean(axis=0)
    Z=a-means
    q=b-b.mean()
    # Explicit two-variable ridge, no matrix inverse.
    l=22+np.sum(Z[:,0]**2)
    r=22+np.sum(Z[:,1]**2)
    off=np.sum(Z[:,0]*Z[:,1])
    v=(Z*q[:,None]).sum(axis=0)
    beta=np.array([v[0]*r-off*v[1],v[1]*l-off*v[0]])/(l*r-off**2)
    z=q-(Z*beta).sum(axis=1)
    g=prior.estimate(z,y[mask])
    return np.array([len(z),*means,b.mean(),*beta,g])


def fit(p,cutoff):
    base=prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    d=prior.predict(z,base)[0][:,1]
    r=z.rv.to_numpy()/d
    x=z[['fast','P22']].to_numpy()
    signals=z[COLS].to_numpy()
    info=np.zeros((3,17,3,7))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        for j in range(3):
            info[H.index(h),TICKERS.index(name),j]=estimate(x[i],signals[i,j],r[i])
    return base,info


def predict(q,model):
    base,info=model
    v,_,c,_,_=prior.predict(q,base)
    d=v[:,1]
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    _,x,m,s,b0,b1,g=np.moveaxis(info[idx],2,0)
    a=q.fast.to_numpy()[:,None]
    u=q.P22.to_numpy()[:,None]
    signal=q[COLS].to_numpy()
    ok=np.isfinite(signal)&np.isfinite(u)
    correction=np.where(ok,g*(signal-s-b0*(a-x)-b1*(u-m)),0.)
    return d[:,None]*np.exp(correction),c,d,ok,correction


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=attach(raw,control.pairs(raw))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,c,i,ok,change=predict(q,model)
                rates=np.column_stack([q.B,c,i,x])
                values=loss(q.rv.to_numpy()[:,None],rates)
                base,common,personal,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),
                        zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,
                        control=common,v0=common,diagonal=personal))
                if block==str(year):
                    for j,rule in enumerate(['C','I','P5','P22','P63']):
                        out=decomposition(q,rates[:,j+1])
                        np.testing.assert_allclose(out['total'],[common,personal,*m][j],rtol=1e-13,atol=1e-14)
                        parts.append(dict(branch=branch,h=h,rule=rule,**out))
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            n,*_,g=model[1][H.index(h),r,j]
                            use=q.ticker.eq(ticker).to_numpy()
                            available=int(ok[use,j].sum())
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                                   gamma=g,available=available,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(BARS).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_531/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,attach(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_531/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=attach(raw,control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_,_,_,_=predict(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=531):
    assert FINAL_APPROVED and n==531
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H531_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_531/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_531/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[531]=rules
    previous.metrics.audit(531,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[531]=rules;previous.core.binding.retained_baseline(531);previous.metrics.old.rmse_comparison(531)
    for rule in rules:previous.metrics.old.benchmark_tables(531,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_531/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_531.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_531.csv',index=False)
    pd.DataFrame(BARS).to_csv(ROOT/'proverka/SOURCES_531.csv',index=False)
    print('531 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
