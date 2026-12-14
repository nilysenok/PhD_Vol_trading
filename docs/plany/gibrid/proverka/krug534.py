"""K537. Independent completed-node replay, no current-day presence gate."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug531 as prior
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS

OUT=ROOT/'proverka/early_534'
EARLY_APPROVED=False
FINAL_APPROVED=False
COLS=['direction','lead','alignment']
CLOCKS={}
PROFILES={}
CLOCK_SOURCES=[]
SUPPORT=[]


def profiles(t,dates):
    """Signed transport, using the full personal calendar before dropping gaps."""
    ticks=pd.to_timedelta(600+10*np.arange(51),unit='min')
    keys=(dates.to_numpy()[:,None]+ticks.to_numpy()).ravel()
    v=t.set_index('timestamp').reindex(keys)
    mass=(v.close*v.volume).to_numpy(float).reshape(-1,51)
    out=np.full((len(dates),50),np.nan)
    for i in range(1,len(dates)):
        ok=np.isfinite(mass[i-1])&np.isfinite(mass[i])
        if ok.sum()<24:continue
        left=mass[i-1,ok].sum();right=mass[i,ok].sum()
        if min(left,right)<=0:continue
        difference=np.zeros(51)
        difference[ok]=mass[i,ok]/right-mass[i-1,ok]/left
        out[i]=np.cumsum(difference)[:50]
    return out


def group_features(raw,profile):
    """One node for each completed union date; no request dates are required."""
    times=pd.DatetimeIndex(sorted(raw.date.unique()))
    Z=np.full((len(times),17,50),np.nan)
    A=np.full((len(times),17),np.nan)
    dates_e=np.full((len(times),17),np.datetime64('NaT'),dtype='datetime64[ns]')
    for i,name in enumerate(TICKERS):
        p=raw.loc[raw.ticker.eq(name)].sort_values('date')
        axis=pd.DatetimeIndex(p.date)
        position=times.get_indexer(axis)
        keep=np.arange(1,len(axis))
        take=position[keep]
        dates_e[take,i]=axis.to_numpy()[keep-1]
        g=profile[name][keep]
        amp=np.abs(g).mean(axis=1)
        np.testing.assert_allclose(amp,p.P22.to_numpy()[keep],rtol=1e-12,atol=1e-14,equal_nan=True)
        normalized=np.zeros_like(g)
        nonzero=amp>1e-12
        normalized[nonzero]=g[nonzero]/amp[nonzero,None]
        normalized[~np.isfinite(amp)]=np.nan
        Z[take,i]=normalized
        activity=p.elapsed.to_numpy()[keep]
        A[take,i]=np.where(np.isfinite(activity),(activity>0).astype(float),np.nan)
    valid=np.isfinite(Z).all(axis=(1,2))&np.isfinite(A).all(axis=1)
    valid&=(dates_e==dates_e[:,:1]).all(axis=1)
    u=Z.mean(axis=2)
    breadth=np.full((len(times),17),np.nan)
    signal=np.full((len(times),17,3),np.nan)
    previous=times.get_indexer(pd.DatetimeIndex(dates_e[:,0]))
    for i in range(17):
        others=np.delete(np.arange(17),i)
        average=u[:,others].mean(axis=1)
        deviation=u[:,others]-average[:,None]
        response=u[:,i]-average
        signal[valid,i,0]=average[valid]
        signal[valid,i,2]=((Z[:,i]*Z[:,others].mean(axis=1)).mean(axis=1)/50)[valid]
        breadth[valid,i]=A[:,others].mean(axis=1)[valid]
        cross=np.zeros((len(times),16));square=cross.copy()
        for k in np.flatnonzero(valid):
            j=previous[k]
            if j<0 or not valid[j]:continue
            assert times[j]==dates_e[k,i] and j<k
            cross[k]=deviation[j]*response[k]
            square[k]=deviation[j]**2
        weights=np.cumsum(cross,axis=0)/(22+np.cumsum(square,axis=0))
        signal[valid,i,1]=((weights*deviation).sum(axis=1)/(1+np.abs(weights).sum(axis=1)))[valid]
    out=[]
    for i,name in enumerate(TICKERS):
        out.append(pd.DataFrame(dict(ticker=name,date=times,breadth=breadth[:,i],
                        source_e=dates_e[:,i],**dict(zip(COLS,signal[:,i].T)))))
    return pd.concat(out,ignore_index=True)


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    pp={}
    for name in TICKERS:
        file=prior.prior.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        t=prior.prior.audit.read(file,prior.prior.FIELDS,end)
        norm=t.astype({k:'float64' for k in prior.prior.FIELDS[1:]}).copy()
        norm['timestamp']=norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name)
        norm=norm.sort_values('timestamp').reset_index(drop=True)
        sha=prior.prior.audit.sha(norm)
        record=pd.read_csv(ROOT/'deep_530/sources.csv').query('end==@end and ticker==@name').iloc[0]
        assert record.rows==len(norm) and record.sha256==sha
        CLOCK_SOURCES.append(dict(end=end,ticker=name,rows=len(norm),sha256=sha))
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        pp[name]=profiles(norm,axis)
    PROFILES[id(raw)]=pp
    CLOCKS[id(raw)]=group_features(raw,pp)
    if not FINAL_APPROVED:
        year=int(end[:4])
        requests=pd.DatetimeIndex(sorted(raw.loc[raw.date.dt.year.eq(year),'date'].unique()))
        nodes=CLOCKS[id(raw)].loc[lambda z:z.ticker.eq(TICKERS[0])].sort_values('date')
        stop=nodes.date.searchsorted(requests,side='left')-1
        ready=np.zeros(len(requests),dtype=bool)
        exists=stop>=0
        ready[exists]=nodes.breadth.notna().to_numpy()[stop[exists]]
        SUPPORT.append(dict(year=year,dates=len(requests),available=int(ready.sum())))
    return raw


def attach(raw,query):
    result=prior.prior.attach(raw,query)
    table=CLOCKS[id(raw)]
    for name,i in query.groupby('ticker').indices.items():
        nodes=table.loc[table.ticker.eq(name)].sort_values('date')
        positions=nodes.date.searchsorted(query.iloc[i].date,side='left')-1
        exists=positions>=0
        for column in ['breadth',*COLS]:
            if column not in result:result[column]=np.nan
            values=np.full(len(i),np.nan)
            values[exists]=nodes[column].to_numpy()[positions[exists]]
            result.loc[result.index[i],column]=values
        for column in ['source_d','source_e']:
            if column not in result:result[column]=pd.NaT
            values=np.full(len(i),np.datetime64('NaT'),dtype='datetime64[ns]')
            source='date' if column=='source_d' else 'source_e'
            values[exists]=nodes[source].to_numpy()[positions[exists]]
            result.loc[result.index[i],column]=values
    return result


def estimate(w,s,y):
    mask=np.isfinite(w).all(axis=1)&np.isfinite(s)
    p=w.shape[1]
    if not mask.any():return np.zeros(2*p+3)
    a=w[mask];b=s[mask]
    means=a.mean(axis=0);center=b.mean()
    Z=a-means
    gram=np.array([[np.sum(Z[:,j]*Z[:,k]) for k in range(p)] for j in range(p)])
    rhs=np.array([np.sum(Z[:,j]*(b-center)) for j in range(p)])
    beta=np.linalg.solve(gram+22*np.eye(p),rhs)
    z=b-center-(Z*beta).sum(axis=1)
    g=prior.prior.estimate(z,y[mask])
    return np.array([len(z),*means,center,*beta,g])


def apply(q,models,columns,signal):
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    info=models[idx]
    p=len(columns)
    means=info[:,1:1+p]
    center=info[:,1+p]
    beta=info[:,2+p:2+2*p]
    gamma=info[:,-1]
    W=q[columns].to_numpy();s=q[signal].to_numpy()
    ok=np.isfinite(W).all(axis=1)&np.isfinite(s)
    delta=np.where(ok,gamma*(s-center-((W-means)*beta).sum(axis=1)),0.)
    return delta,ok


def fit(p,cutoff):
    base=prior.prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    C=prior.prior.predict(z,base)[0][:,1]
    width=np.zeros((3,17,7));info=np.zeros((3,17,3,9))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        width[H.index(h),TICKERS.index(name)]=estimate(z[['fast','P22']].to_numpy()[i],z.breadth.to_numpy()[i],z.rv.to_numpy()[i]/C[i])
    correction,_=apply(z,width,['fast','P22'],'breadth')
    r=z.rv.to_numpy()/(C*np.exp(correction))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        for j,s in enumerate(COLS):
            info[H.index(h),TICKERS.index(name),j]=estimate(z[['fast','P22','breadth']].to_numpy()[i],z[s].to_numpy()[i],r[i])
    return base,width,info


def predict(q,model):
    base,width,info=model
    C=prior.prior.predict(q,base)[0][:,1]
    beta,available=apply(q,width,['fast','P22'],'breadth')
    D=C*np.exp(beta)
    v=[];changes=[];ready=[]
    for j,s in enumerate(COLS):
        change,ok=apply(q,info[:,:,j,:],['fast','P22','breadth'],s)
        v.append(D*np.exp(change));changes.append(change);ready.append(ok)
    return np.array(v).T,C,D,np.array(ready).T,np.array(changes).T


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
                            n,*_,g=model[2][H.index(h),r,j]
                            beta=model[1][H.index(h),r,-1]
                            use=q.ticker.eq(ticker).to_numpy()
                            available=int(ok[use,j].sum())
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                                   beta=beta,gamma=g,available=available,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(SUPPORT).to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_534/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,attach(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_534/REZ.csv').is_file()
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
def forecasts(period,h,n=534):
    assert FINAL_APPROVED and n==534
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H534_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_534/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_534/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[534]=rules
    previous.metrics.audit(534,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[534]=rules;previous.core.binding.retained_baseline(534);previous.metrics.old.rmse_comparison(534)
    for rule in rules:previous.metrics.old.benchmark_tables(534,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_534/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_534.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_534.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_534.csv',index=False)
    print('534 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
