"""Independent K522 verifier. Uses only previous auditors, no implementation imports."""
from pathlib import Path
import sys
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug518 as old
from krug518 import ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,prior,regress,gamma

OUT=ROOT/'proverka/early_519'
EARLY_APPROVED=False
FINAL_APPROVED=False
INPUTS=[]
SOURCES=[]
TICKS=pd.to_timedelta(np.arange(600,1101,10),unit='min')


def digest(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df,index=False).to_numpy().tobytes()).hexdigest()


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=digest(raw)
    if not FINAL_APPROVED:
        ref=pd.read_csv(ROOT/'g006/checks/k517/INPUTS.csv').set_index('branch')
        row=ref.loc['full' if end.startswith('2016') else 'T2019']
        assert row.sha256==sha and row.n==len(raw)
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    return raw


def profile(table,dates):
    assert not table.timestamp.duplicated().any()
    assert dates.is_unique and dates.is_monotonic_increasing
    grid=(dates.to_numpy()[:,None]+TICKS.to_numpy()).ravel()
    match=table.set_index('timestamp').reindex(grid)
    c=match.close.to_numpy(float).reshape(-1,51)
    v=match.volume.to_numpy(float).reshape(-1,51)
    ok=(np.isfinite(c)&(c>0)&np.isfinite(v)&(v>=0)).all(axis=1)
    u=c*v
    total=u.sum(axis=1)
    use=ok&np.isfinite(total)&(total>0)
    p=u[use]/total[use,None]
    np.testing.assert_allclose(p.sum(axis=1),1.,rtol=0,atol=1e-14)
    out=np.full(len(dates),np.nan)
    if len(p)>22:
        windows=np.lib.stride_tricks.sliding_window_view(p[:-1],22,axis=0)
        q=windows.mean(axis=2)
        out[np.flatnonzero(use)[22:]]=np.sum((p[22:]-q)**2,axis=1)
    return out,dict(personal=len(dates),complete=int(use.sum()),eligible=int(np.isfinite(out).sum()),
                    missed=int((~np.isfinite(c)).any(axis=1).sum()),bad_volume=int((~np.isfinite(v)|(v<0)).any(axis=1).sum()),
                    zero_total=int((ok&(total==0)).sum()))


def read_bars(ticker,end,dates):
    ref=pd.read_csv(ROOT/'proverka/BAR141_INPUT_AUDIT.csv').set_index(['period','ticker'])
    path=Path(ref.loc[('full',ticker),'source'])
    assert path.name==ticker+'.parquet' and path.parent.name=='candles_10m'
    begin=pd.Timestamp('2014-01-01')
    stop=pd.Timestamp(end)+pd.Timedelta(days=1)
    assert stop<=pd.Timestamp('2026-02-04')
    fields=['timestamp','close','volume']
    one=pd.read_parquet(path,columns=fields,filters=[('timestamp','>=',begin),('timestamp','<',stop)])
    assert one.timestamp.ge(begin).all() and one.timestamp.lt(stop).all() and one.timestamp.is_unique
    src=ds.dataset(path,format='parquet')
    f=ds.field('timestamp')
    two=src.to_table(columns=fields,filter=(f>=begin)&(f<stop),use_threads=False).to_pandas()
    pd.testing.assert_frame_equal(one.reset_index(drop=True),two.reset_index(drop=True),check_exact=True)
    assert digest(one)==digest(two)
    values,stats=profile(one,dates)
    SOURCES.append(dict(end=end,ticker=ticker,rows=len(one),last=one.timestamp.max(),
                        sha256=digest(one),sha256_profile=digest(pd.DataFrame({'d':dates,'H':values})),**stats))
    return values


def inputs(raw,end):
    out=[]
    for ticker in TICKERS:
        d=pd.DatetimeIndex(raw.date.loc[raw.ticker.eq(ticker)].sort_values())
        out.append(pd.DataFrame(dict(ticker=ticker,date=d,H=read_bars(ticker,end,d))))
    return pd.concat(out,ignore_index=True)


def queries(raw,request,profile_table):
    q=old.queries(raw,request,None)
    bydate=raw.sort_values(['ticker','date']).copy()
    bydate['direction']=np.sign(bydate.groupby('ticker').rv.diff())
    lookup=bydate.merge(profile_table,on=['ticker','date'],how='left',validate='one_to_one')
    lookup=lookup.set_index(['ticker','date'])
    matched=lookup.reindex(pd.MultiIndex.from_arrays([q.ticker,q.d]))
    return q.assign(direction=matched.direction.to_numpy(),H=matched.H.to_numpy())


def pairs(raw,profile_table):
    p=control.pairs(raw)
    q=queries(raw,p[['ticker','date']],profile_table)
    np.testing.assert_allclose(q.x,p.x,rtol=0,atol=0,equal_nan=True)
    return p.assign(direction=q.direction,H=q.H)


def uncertainty(q,c):
    x=q.loc[q.rv.gt(0)]
    quarters=x.tp.dt.to_period('Q').to_numpy()
    names=np.unique(quarters)
    a=x.X.to_numpy(float)
    b=np.log(x.rv.to_numpy())
    if len(names)<3 or control.moment(a,b) is None:
        return np.nan
    slopes=[]
    for name in names:
        keep=quarters!=name
        m=control.moment(a[keep],b[keep])
        if m is None:
            return np.nan
        slopes.append(control.shrink(m,keep.sum(),c))
    return np.sqrt((len(names)-1)*np.var(slopes))


def logcosh(z):
    z=np.asarray(z,float)
    assert not np.isinf(z).any()
    observed=np.isfinite(z)
    out=np.full(z.shape,np.nan)
    out[observed]=np.logaddexp(z[observed],-z[observed])-np.log(2.)
    return out


def signals(p,s):
    x=p.x.to_numpy()
    return np.stack((logcosh(s*x) if np.isfinite(s) else np.full(len(p),np.nan),
                     abs(x)*p.direction.to_numpy(),x*p.H.to_numpy()),axis=1)


def fit(p,cutoff):
    personal=control.fit(p,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[eligible].copy()
    z['r']=z.rv.to_numpy()/control.predict(z,personal)[0][:,1]
    result={}
    scales={}
    for ticker in TICKERS:
        for h in H:
            q=z.loc[z.ticker.eq(ticker)&z.h.eq(h)]
            s=uncertainty(q,personal['stats'][ticker,h]['c'])
            scales[ticker,h]=s
            for k,v in zip(K,signals(q,s).T):
                ok=np.isfinite(v)
                x=q.x.to_numpy()[ok]
                r=q.r.to_numpy()[ok]
                a,b=regress(x,v[ok],r)
                g=gamma(v[ok]-a-b*x,r)
                result[ticker,h,k]=(a,b,g,len(x))
    return personal,scales,result


def predict(q,model):
    personal,scales,coef=model
    V=control.predict(q,personal)[0][:,1]
    X=np.repeat(V[:,None],3,axis=1)
    avail=np.zeros_like(X,dtype=bool)
    change=np.zeros_like(X,dtype=bool)
    for (ticker,h),ix in q.groupby(['ticker','h'],sort=False).indices.items():
        part=q.iloc[ix]
        m=signals(part,scales[ticker,h])
        for j,k in enumerate(K):
            a,b,g,_=coef[ticker,h,k]
            v=m[:,j]
            ok=np.isfinite(v)&np.isfinite(V[ix])
            dz=g*(v[ok]-a-b*part.x.to_numpy()[ok])
            X[ix[ok],j]*=np.exp(dz)
            avail[ix[ok],j]=True
            change[ix[ok],j]=np.abs(dz)>1e-12
    return X,V,avail,change

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw,inputs(raw,f'{year}-12-31'))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            X,V,ok,changed=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                for h in H:
                    x=q.loc[q.h.eq(h)&q.rv.gt(0)]
                    assert (x.estimate>0).all()
                    def score(name):
                        return x.assign(loss=loss(x.rv,x[name])).groupby('ticker').loss.mean().mean()
                    base=score('B');estimate=score('estimate')
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(x),names=x.ticker.nunique(),
                                     zeros=int((q.h.eq(h)&q.rv.eq(0)).sum()),base=base,model=estimate,
                                     delta=estimate-base,control=score('V')))
                    if block==str(year):
                        for ticker in TICKERS:
                            idx=(q.ticker.eq(ticker)&q.h.eq(h)&q.rv.gt(0)).to_numpy()
                            _,_,g,n=model[2][ticker,h,k]
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,gamma=g,n=n,
                                                    available=int(ok[idx,j].sum()),changed=int(changed[idx,j].sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)


    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)
    pd.DataFrame(SOURCES).to_csv(OUT/'SOURCES.csv',index=False)


import compact519
from krugi141_143 import daily as legacy_activity
LEGACY=[]


def verify_legacy(raw,period,end):
    assert FINAL_APPROVED
    start=pd.Timestamp('2014-01-01')
    upper=pd.Timestamp(end)+pd.Timedelta(days=1)
    assert upper<=pd.Timestamp('2026-02-04')
    ref=pd.read_csv(ROOT/'proverka/BAR141_INPUT_AUDIT.csv').set_index(['period','ticker'])
    fields=['timestamp','open','high','low','close','volume']
    for ticker in TICKERS:
        oldrow=ref.loc[(period,ticker)]
        path=Path(oldrow.source)
        assert path.name==ticker+'.parquet' and path.parent.name=='candles_10m'
        bars=pd.read_parquet(path,columns=fields,filters=[('timestamp','>=',start),('timestamp','<',upper)])
        assert bars.timestamp.ge(start).all() and bars.timestamp.lt(upper).all()
        assert len(bars)==oldrow.raw_rows and bars.timestamp.is_unique
        key=next(r for r in SOURCES if r['end']==end and r['ticker']==ticker)
        assert digest(bars[['timestamp','close','volume']])==key['sha256']
        activity=legacy_activity(bars,ticker)
        sha=hashlib.sha256(activity.to_csv().encode()).hexdigest()
        assert sha==oldrow.sha256_normalized and len(activity)==oldrow.daily_rows
        LEGACY.append(dict(period=period,ticker=ticker,sha256_141=sha))
    rv=pd.read_csv(ROOT/'proverka/INPUTS511_AUDIT.csv').set_index('period').loc[period]
    assert len(raw)==rv.rv_rows
    check=pd.read_parquet(prior.PRICE,columns=['ticker','date','rv'],filters=[('date','>=',start),('date','<',upper)])
    assert digest(check)==rv.sha256_rv
    pd.testing.assert_frame_equal(check.sort_values(['ticker','date']).reset_index(drop=True),raw,check_exact=True)
    print('PASS 519 original RV and historical 141 activity hashes',period,flush=True)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_519/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    profiles=inputs(raw,end)
    verify_legacy(raw,period,end)
    return raw,(pairs(raw,profiles),profiles)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_519/REZ.csv').is_file()
    return fit(final_history(period)[1][0],cutoff)


def levels(raw,p,query,U,period):
    q=queries(raw,query[['ticker','date','h']],p[1])
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_,_,_=predict(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=519):
    assert FINAL_APPROVED and n==519
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H519_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_519/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_519/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[519]=rules
    previous.metrics.audit(519,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[519]=rules;previous.core.binding.retained_baseline(519);previous.metrics.old.rmse_comparison(519)
    for rule in rules:previous.metrics.old.benchmark_tables(519,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_519/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_519.csv',index=False)
    pd.DataFrame(SOURCES).to_csv(ROOT/'proverka/SOURCES_519.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_519.csv',index=False)
    pd.DataFrame(LEGACY).to_csv(ROOT/'proverka/LEGACY_519.csv',index=False)
    print('519 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
