"""K585 independent code. K582 checked routines produce the common three inputs."""
from krug579 import (ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,origin,previous,
                     STATES,COEF,SOURCES,BAR_SOURCES,FIELDS,fit,pairs,attach,clock)
import krug579 as old
import numpy as np
import pandas as pd
import argparse,hashlib,subprocess
from math import fsum
OUT=ROOT/'proverka/early_582'
EARLY_APPROVED=FINAL_APPROVED=False
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','8d5afcdd1:docs/plany/gibrid/kartochki/K585_krug582.md'],cwd=ROOT)).hexdigest()
INTERACTIONS=[]

def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED
    old.FINAL_APPROVED=FINAL_APPROVED
    return old.read_raw(end)

def hypothetical(raw,state,dates):
    """Fixed dates from requests only. Derive each last personal observation independently."""
    dates=pd.DatetimeIndex(sorted(set(dates)))
    blocks=[]
    for ticker in sorted(TICKERS):
        tape=raw.loc[raw.ticker.eq(ticker),['date','rv']].sort_values('date')
        axis=pd.DatetimeIndex(tape.date)
        assert axis.is_unique and axis.equals(state[ticker].index)
        values=tape.rv.to_numpy(float).copy()
        if ticker=='IRAO':values[axis==BAD]=np.nan
        # labels and prices at request time never enter the prefix
        before=axis.searchsorted(dates,side='left')
        last=np.full(len(dates),np.datetime64('NaT'),dtype='datetime64[ns]')
        has=before>0;last[has]=axis.to_numpy()[before[has]-1]
        assert (last[has]<dates[has].to_numpy()).all()
        basis=np.full(len(dates),np.nan)
        for j in np.flatnonzero(before>=22):
            window=values[before[j]-22:before[j]]
            if (window>0).all() and np.isfinite(window).all():
                basis[j]=np.mean(window)
        tab=state[ticker].reindex(pd.DatetimeIndex(last)).reset_index(drop=True)
        blocks.append(tab.assign(date=dates,ticker=ticker,B=basis,feature_source=last))
    cal=pd.concat(blocks,ignore_index=True)
    assert len(cal)==17*len(dates)
    return cal

def same(cal,q):
    check=['B','feature_source']+list(FIELDS)
    keys=['date','ticker']
    a=cal.set_index(keys)[check]
    b=q.set_index(keys)[check]
    assert b.index.isin(a.index).all()
    pd.testing.assert_frame_equal(a.loc[b.index],b,check_exact=True,check_dtype=False)

def edge(raw,q,model,year,h):
    state=STATES[id(raw)]
    for s in sorted({q.date.min(),q.date.max(),raw.date.max()}):
        short=raw[raw.date<s].copy()
        trimmed={t:tab.loc[tab.index<s].copy() for t,tab in state.items()}
        a=hypothetical(raw,state,[s]);b=hypothetical(short,trimmed,[s])
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        path=groups(a,model,h);short_path=groups(b,model,h)
        for x,y in zip(path[1:],short_path[1:]):np.testing.assert_array_equal(x,y)
        print('PREOPEN',year,h,s.date(),'names',len(a),'active',len(path[0]),flush=True)

def compose(U,G):
    assert U.shape==G.shape and U.ndim==2 and U.shape[1]==17
    assert np.isfinite(U).all() and np.isfinite(G).all() and (U>0).all() and (G>0).all()
    total=lambda x:np.asarray([fsum(row) for row in x])
    a=total(G)/total(U)
    L=U*a[:,None];R=G/a[:,None]
    transfer=np.empty_like(L)
    for i in range(17):
        others=np.arange(17)!=i
        transfer[:,i]=U[:,i]*(total(G[:,others])/total(U[:,others]))
    np.testing.assert_allclose(total(L),total(G),rtol=1e-14,atol=0.)
    np.testing.assert_allclose(total(R),total(U),rtol=1e-14,atol=0.)
    np.testing.assert_allclose((L/U)*R,G,rtol=1e-14,atol=0.)
    return np.stack((L,R,transfer),axis=-1)

def groups(calendar,model,h):
    assert not calendar.duplicated(['date','ticker']).any()
    assert calendar.ticker.isin(TICKERS).all()
    q=calendar.sort_values(['date','ticker']).reset_index(drop=True)
    P=np.full((len(q),3),np.nan);U=np.full(len(q),np.nan)
    for name,ids in q.groupby('ticker').indices.items():
        job=model[1].get((h,name))
        if job is None or job['eligible']<22 or job['n']<22 or job['c']<=0:continue
        r=q.iloc[ids]
        ids=ids[(r.B.gt(0)&r.N1.ge(2)&r.N2.ge(2)&r.date.ge(START)&r[list(FIELDS[:6])].notna().all(axis=1)).to_numpy()]
        if not len(ids):continue
        rows=q.iloc[ids]
        assert (rows.feature_source<rows.date).all()
        F=rows.B.to_numpy()*job['level']
        for j,k in enumerate(K):
            cell=(rows['t'+str(k)]*2+rows['x'+str(k)]).to_numpy(int)
            P[ids,j]=job['co'][k,'P']['values'][cell]*F
            val=job['co'][k,'T']['values'][cell]*F
            if j:np.testing.assert_array_equal(U[ids],val)
            else:U[ids]=val
    dates=q.date.where(np.isfinite(U)&np.isfinite(P).all(1))
    idx=q.date.isin(dates.value_counts().loc[lambda n:n==17].index).to_numpy()
    G=P[idx].mean(axis=1)
    return q[idx],compose(U[idx].reshape(-1,17),G.reshape(-1,17)).reshape(-1,3),G,U[idx]

def apply(q,calendar,model,I0):
    P=np.repeat(I0[:,None],3,1);T=P.copy();V=P.copy();ready=np.zeros_like(P,dtype=bool)
    for h,ids in q.groupby('h').indices.items():
        dates=q.date.iloc[ids].unique()
        allq,y,g,u=groups(calendar.loc[calendar.date.isin(dates)],model,h)
        key=lambda r:pd.MultiIndex.from_frame(r[['date','ticker']])
        loc=key(allq).get_indexer(key(q.iloc[ids]));ok=loc>=0
        target=ids[ok];index=loc[ok]
        P[target]=y[index];T[target]=g[index,None];V[target]=u[index,None];ready[target]=True
    return P,T,V,ready

def predict(raw,q,model,details=False):
    _,D0,I0,_,_,_=old.predict(q,model)
    cal=hypothetical(raw,STATES[id(raw)],q.date)
    same(cal,q)
    P,T,V,ready=apply(q,cal,model,I0)
    if details:
        arg=np.log(np.stack((P,V,T),axis=2)/I0[:,None,None])
        return P,D0,I0,T,V,ready,arg
    return P,D0,I0,T,V,ready

def identity(q,P,T,V,ok):
    active=ok[:,0];Y=q.rv.to_numpy()[active];U=V[active,0];G=T[active,0]
    A=P[active,0];B=P[active,1]
    direct=loss(Y,G)+loss(Y,U)-loss(Y,A)-loss(Y,B)
    cross=(Y/U)*(U/A-1)*(U/B-1)
    resid=np.max(abs(direct-cross),initial=0.)
    np.testing.assert_allclose(direct,cross,atol=1e-11,rtol=1e-12)
    out=np.zeros(len(q));out[active]=cross
    return dict(n=len(q),active=int(active.sum()),cross=pd.Series(out).groupby(q.ticker.to_numpy()).mean().mean(),identity_max=resid)

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];parts=[];diagnostics=[];prefix=None
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        if prefix is not None:
            for ticker,tab in prefix.items():pd.testing.assert_frame_equal(tab,STATES[id(raw)][ticker].loc[tab.index])
        else:prefix={ticker:tab.copy() for ticker,tab in STATES[id(raw)].items()}
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fit(p,start)
            for h in H:
                allq=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.eq(h)]
                if block==str(year):edge(raw,allq,model,year,h)
                q=allq[allq.rv.gt(0)];P,D,I,T,V,ok,_=predict(raw,q,model,True)
                rates=np.column_stack([q.B,D,I,P,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    check=identity(q,P,T,V,ok)
                    if h==22:INTERACTIONS.append(dict(year=year,**check))
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl=predict(raw,allq,model,True)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'))
                            beta=np.nan if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if job is None else job['eligible'],available=int(good.sum()),beta=beta,sign=0. if abs(beta)<=1e-12 else np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY582',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('interaction',INTERACTIONS),('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('bar_sources',BAR_SOURCES)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early582; two-prefix features exact; no evaluation reads',flush=True)


clock=previous.clock
# Final harness uses only independently implemented older metric and D0 auditors.
from functools import lru_cache
INPUTS=clock.old.INPUTS;CLOCK_SOURCES=clock.old.CLOCK_SOURCES;COMPONENT_SOURCES=clock.old.COMPONENT_SOURCES
COVER=[];FAIL=[];NUMERICAL=[];BASE='H152_P22'
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end);return raw,pairs(raw)
@lru_cache(None)
def registered_model(period,cut):
    model=fit(final_history(period)[1],cut)
    return model
def levels(raw,p,query,U,period):
    q=attach(raw,clock.old.control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,1);ready=np.zeros_like(X,dtype=bool);quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1');frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter));cut=frozen if quarter==initial else quarter.start_time
        V,*_=predict(raw,q.iloc[idx],registered_model(period,cut));ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx]);ready[idx]=ok
        for i in idx[ok.all(1)]:COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cut))
    return X,ready
@lru_cache(None)
def forecasts(period,h,n=582):
    assert FINAL_APPROVED and n==582
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H582_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready582']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_582.csv').exists()
    global anchor
    anchor=clock.old.load('krug507');rules=('P5','P22','P63')
    import hashlib,time
    def wait(path):
        start=time.monotonic()
        while not path.exists():
            if time.monotonic()-start>1200:raise TimeoutError(str(path))
            time.sleep(3)
    records=[]
    for period in ('full','T2019','extended'):
        for h in H:
            for rule,p in forecasts(period,h).items():
                cols=['x1','x2','x3','b1','b2','b3','B',f'H582_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_582.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H582_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready582.to_numpy()
                wait(DATA/f'krug_582/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_582/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent582',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_582.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_582.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_582.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_582/CHANNELS.csv')
    anchor.metrics.old.RULES[582]=rules
    anchor.metrics.audit(582,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[582]=rules;anchor.core.binding.retained_baseline(582);anchor.metrics.old.rmse_comparison(582)
    for rule in rules:anchor.metrics.old.benchmark_tables(582,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_582/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_582.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_582.csv',index=False)
    pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_582.csv',index=False)
    print('PASS independent582 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K585_krug582.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_582.md').exists()
        audit_final()
