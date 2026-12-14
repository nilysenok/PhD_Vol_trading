"""K531 independent verifier, only previous audit libraries."""
from pathlib import Path
import sys
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug513 as prior
from krug513 import ROOT,DATA,TICKERS,K,BAD,loss,load
import compact519
sys.path.insert(0,str(ROOT/'g006/checks/k517'))
import memory as control

OUT=ROOT/'proverka/early_528'
EARLY_APPROVED=False
FINAL_APPROVED=False
H=(1,5,22)
INPUTS=[]


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
    directory=ROOT/'proverka'
    ref=pd.read_csv(directory/('INPUTS_519.csv' if FINAL_APPROVED else 'early_519/INPUTS.csv')).set_index('end')
    row=ref.loc[end]
    assert row.sha256==sha and row.rows==len(raw)
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    snap=pd.read_csv(ROOT/'g006/checks/a522/inputs.csv')
    records=snap.loc[snap.end.eq(end)]
    assert set(records.ticker)==set(TICKERS) and records.panel_sha256.eq(sha).all()
    return raw


def scale(z,trace=None):
    assert not z.duplicated(['ticker','tp']).any()
    day,date=pd.factorize(z.tp,sort=True)
    name=pd.Index(TICKERS).get_indexer(z.ticker)
    assert (name>=0).all() and (day>=0).all()
    r=z.rv.to_numpy(float)/z.B.to_numpy(float)
    n=np.bincount(name,minlength=17)
    m=np.bincount(day)
    sums=np.bincount(name,weights=r,minlength=17)
    C=(r.sum()+17)/(len(r)+17)
    I=(sums+17*C)/(n+17)
    dayavg=np.bincount(day,weights=r)/m
    ok=(m==17)&(dayavg>0)
    use=ok[day]
    share=np.bincount(name[use],weights=r[use]/dayavg[day[use]],minlength=17)
    p5=C*(share+17)/(ok.sum()+17)
    a=I.copy()
    d=np.ones(len(m))
    def criterion():
        ad=a[name]*d[day]
        return (r/ad+np.log(ad)).sum()+17*((C/a+np.log(a)).sum()+(1/d+np.log(d)).sum())
    if trace is not None:trace.append(criterion())
    for _ in range(32):
        d=(np.bincount(day,weights=r/a[name])+17)/(m+17)
        if trace is not None:trace.append(criterion())
        a=(np.bincount(name,weights=r/d[day],minlength=17)+17*C)/(n+17)
        if trace is not None:trace.append(criterion())
    v=np.zeros(17)
    use=n>=2
    for i in np.flatnonzero(use):
        v[i]=np.var(r[name==i],ddof=0)/n[i]
    w=(np.minimum(v[:,None],v)+1e-12)/(np.maximum(v[:,None],v)+1e-12)
    w*=use[:,None]&use[None,:]
    np.fill_diagonal(w,0)
    den=w.sum(axis=1)
    prior=np.divide(np.sum(w*I[None,:],axis=1),den,out=np.full(17,C),where=den>0)
    p63=(sums+17*prior)/(n+17)
    factors=np.column_stack([np.full(17,C),I,p5,a,p63])
    assert np.isfinite(factors).all() and (factors>0).all()
    np.testing.assert_allclose(factors[n==0],C,rtol=1e-14)
    return factors,n


def fit(p,cutoff):
    z=p.loc[p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
            &~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    return {h:scale(z[z.h==h]) for h in H}


def predict(q,model):
    factors=np.stack([model[h][0] for h in H])
    rows=pd.Index(TICKERS).get_indexer(q.ticker)
    horizons=pd.Index(H).get_indexer(q.h)
    assert (rows>=0).all() and (horizons>=0).all()
    forecasts=factors[horizons,rows]*q.B.to_numpy()[:,None]
    return forecasts[:,2:],forecasts[:,0],forecasts[:,1],None,None


def decomposition(q,f):
    ratios=q.rv.to_numpy(float)/np.asarray(f,float)
    assert np.all(ratios>0)
    dates,_=pd.factorize(q.tp,sort=True)
    names,n=np.unique(q.ticker,return_inverse=True)
    assert len(names)==17
    w=1/(17*np.bincount(n)[n])
    pop=np.bincount(dates,weights=w)
    mean=np.bincount(dates,weights=w*ratios)/pop
    local=ratios/mean[dates]
    total=np.sum(w*loss(ratios,1.))
    market=np.sum(pop*loss(mean,1.))
    personal=np.sum(w*loss(local,1.))
    np.testing.assert_allclose(total,market+personal,atol=1e-14,rtol=1e-13)
    return dict(market=market,personal=personal,total=total)


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=control.pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,c,i,_,_=predict(q,model)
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
                        common,personal,*a=model[h][0][r]
                        for j,k in enumerate(K):
                            changed=int((q.ticker.eq(ticker)&(abs(np.log(a[j]/common))>1e-12)).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=model[h][1][r],
                                                   common=common,personal=personal,factor=a[j],changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_528/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,control.pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_528/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=control.features(raw,query[['ticker','date','h']])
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
def forecasts(period,h,n=528):
    assert FINAL_APPROVED and n==528
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H528_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_528/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_528/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[528]=rules
    previous.metrics.audit(528,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[528]=rules;previous.core.binding.retained_baseline(528);previous.metrics.old.rmse_comparison(528)
    for rule in rules:previous.metrics.old.benchmark_tables(528,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_528/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_528.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_528.csv',index=False)
    print('528 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
