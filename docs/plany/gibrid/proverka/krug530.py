"""K533. Independent review from registered contract and audited K531."""
from functools import lru_cache
import argparse
import numpy as np
import pandas as pd
import krug528 as prior
from krug528 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition
from krug522 import audit
from krug518 import gamma

OUT=ROOT/'proverka/early_530'
EARLY_APPROVED=False
FINAL_APPROVED=False
BARS=[]
BOUNDS=dict(A=(2014,2016),B=(2016,2017),C=(2014,2018),D=(2018,2019))
FIELDS=['timestamp','open','high','low','close','volume']
FLOW=['P5','P22','P63']


def signals(t,dates):
    assert dates.is_unique and dates.is_monotonic_increasing and t.timestamp.is_unique
    assert (t[['open','close','low','high']]>0).all().all() and (t.volume>=0).all()
    assert np.isfinite(t[FIELDS[1:]].to_numpy()).all()
    ticks=pd.to_timedelta(600+10*np.arange(51),unit='min')
    keys=(dates.to_numpy()[:,None]+ticks.to_numpy()).flatten()
    grid=t.set_index('timestamp').reindex(keys)
    op,c,v=[grid[k].to_numpy(float).reshape(-1,51) for k in ('open','close','volume')]
    p=c*v
    z=np.log(c/op)**2
    valid=np.isfinite(p)
    out=np.full((len(dates),3),np.nan)
    def mass(x,m):return np.where(m,x,0.).sum(axis=1)
    w=mass(p,valid)
    a=mass(z,valid)
    ok=(valid.sum(axis=1)>=24)&(w>0)&(a>0)
    out[ok,0]=1-np.nansum(np.sqrt((p[ok]/w[ok,None])*(z[ok]/a[ok,None])),axis=1)
    both=valid[1:]&valid[:-1]
    d=mass(p[1:],both)
    e=mass(p[:-1],both)
    ok=(both.sum(axis=1)>=24)&(d>0)&(e>0)
    change=p[1:][ok]/d[ok,None]-p[:-1][ok]/e[ok,None]
    out[np.flatnonzero(ok)+1,1]=np.abs(np.where(both[ok],change,0.).cumsum(axis=1)[:,:50]).mean(axis=1)
    current=valid[:,1:]&valid[:,:-1]
    flat=current&(c[:,1:]==c[:,:-1])
    u=mass(p[:,1:],current)
    count=current.sum(axis=1)
    ok=(count>=24)&(u>0)
    out[ok,2]=mass(p[:,1:],flat)[ok]/u[ok]-flat.sum(axis=1)[ok]/count[ok]
    return pd.DataFrame(out,index=dates,columns=FLOW)


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    inventory=pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv').set_index(['source_id','block','ticker'])
    own=[]
    for name in TICKERS:
        file=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        t=audit.read(file,FIELDS,end)
        norm=t.astype({k:'float64' for k in FIELDS[1:]}).copy()
        norm['timestamp']=norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name)
        norm=norm.sort_values('timestamp').reset_index(drop=True)
        for k,(lo,hi) in BOUNDS.items():
            if hi>int(end[:4])+1:continue
            u=norm.loc[(norm.timestamp.dt.year>=lo)&(norm.timestamp.dt.year<hi)]
            old=inventory.loc[('S02',k,name)]
            assert len(u)==old.rows and audit.sha(u)==old.sha256_normalized
        BARS.append(dict(end=end,ticker=name,rows=len(norm),sha256=audit.sha(norm)))
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        own.append(signals(norm,dates).assign(ticker=name).reset_index())
    return raw.merge(pd.concat(own),on=['ticker','date'],validate='one_to_one',how='left')


def attach(raw,query):
    m=np.full((len(query),3),np.nan)
    x=np.full(len(query),np.nan)
    for name,i in query.groupby('ticker').indices.items():
        p=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=p.date.searchsorted(query.iloc[i].date,side='left')
        take=stop>0
        ix=i[take]
        m[ix]=p[FLOW].to_numpy()[stop[take]-1]
        a=p.rv.to_numpy()[stop[take]-1]
        b=query.B.to_numpy()[ix]
        x[ix]=(a-b)/(a+b)
    result=query.assign(fast=x)
    result[FLOW]=m
    return result


def estimate(s,r):
    if not np.any(s):return 0.
    return gamma(s,r)


def fit(p,cutoff):
    fixed=prior.fit(p,cutoff)
    z=p.loc[p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
            &~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    levels=np.zeros((3,17,2))
    info=np.zeros((3,17,3,5))
    for j,h in enumerate(H):
        levels[j,:,0]=fixed[h][0][:,3]
        zh=z[z.h==h]
        for i,name in enumerate(TICKERS):
            t=zh[zh.ticker==name]
            x=t.fast.to_numpy()
            r=t.rv.to_numpy()/(t.B.to_numpy()*levels[j,i,0])
            delta=estimate(x,r)
            levels[j,i,1]=delta
            for k,signal in enumerate(FLOW):
                m=t[signal].to_numpy()
                valid=np.isfinite(m)
                if not valid.any():continue
                xx=x[valid];mm=m[valid]
                xc=xx-xx.mean();mc=mm-mm.mean()
                slope=np.sum(xc*mc)/(22+np.sum(xc**2))
                g=estimate(mc-slope*xc,r[valid]/np.exp(delta*xx))
                info[j,i,k]=[len(xx),xx.mean(),mm.mean(),slope,g]
    return levels,info


def predict(q,model):
    j=pd.Index(H).get_indexer(q.h);i=pd.Index(TICKERS).get_indexer(q.ticker)
    assert (j>=0).all() and (i>=0).all()
    a,delta=model[0][j,i].T
    n,mx,mm,slope,g=np.moveaxis(model[1][j,i],2,0)
    x=q.fast.to_numpy()
    f=q.B.to_numpy()*a
    d=f*np.exp(delta*x)
    m=q[FLOW].to_numpy()
    ok=np.isfinite(m)
    adjust=np.where(ok,g*((m-mm)-slope*(x[:,None]-mx)),0.)
    return d[:,None]*np.exp(adjust),f,d,ok,adjust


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
                        delta=model[0][H.index(h),r,1]
                        for j,k in enumerate(K):
                            n,_,_,slope,g=model[1][H.index(h),r,j]
                            use=q.ticker.eq(ticker).to_numpy()
                            available=int(ok[use,j].sum())
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                                   delta=delta,gamma=g,slope=slope,available=available,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(BARS).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_530/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,attach(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_530/REZ.csv').is_file()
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
def forecasts(period,h,n=530):
    assert FINAL_APPROVED and n==530
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H530_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_530/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_530/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[530]=rules
    previous.metrics.audit(530,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[530]=rules;previous.core.binding.retained_baseline(530);previous.metrics.old.rmse_comparison(530)
    for rule in rules:previous.metrics.old.benchmark_tables(530,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_530/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_530.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_530.csv',index=False)
    pd.DataFrame(BARS).to_csv(ROOT/'proverka/SOURCES_530.csv',index=False)
    print('530 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
