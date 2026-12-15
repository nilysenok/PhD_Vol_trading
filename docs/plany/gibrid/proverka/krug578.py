"""Independent K581. New mechanisms; no executor implementation imported."""
from math import fsum
import argparse
import hashlib
import subprocess
import numpy as np
import pandas as pd
import krug558 as origin
import krug572 as previous
from krug572 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_578'
STATES={};COEF=[];SOURCES=[]
FIELDS=('x5','x22','x63','t5','t22','t63','N','e')
import importlib.util
_spec=importlib.util.spec_from_file_location('s16_independent578',ROOT/'g006/checks/s16/audit.py')
s16=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(s16)
MARKETS=[];PAST_MARKETS={}


def states(C,B,A,valid):
    C=np.asarray(C,dtype=np.int64);B=np.asarray(B,dtype=np.int64);A=np.asarray(A,dtype=np.int64);valid=np.asarray(valid,bool)
    assert C.shape==B.shape==A.shape==valid.shape and C.ndim==1
    assert np.isin(C,[0,1]).all() and np.isin(B,[0,1]).all() and np.isin(A,[0,1]).all()
    N=int(valid.sum());edge=valid[:-1]&valid[1:];e=int(edge.sum())
    if not e:return np.full(3,np.nan),dict(N=N,e=e,a=0,d=0,m=0,lead=0,pairs=0)
    D=C*B;S=D*A
    a=int(A[valid].sum());d=int(D[valid].sum());m=int(S[valid].sum())
    lead=int((D[:-1]*A[1:]-A[:-1]*D[1:])[edge].sum())
    repeat=int((S[:-1]*S[1:])[edge].sum())
    x=np.array([N*m>d*a,lead>0,N*(N-1)*repeat>e*m*(m-1)],float)
    return x,dict(N=N,e=e,a=a,d=d,m=m,lead=lead,pairs=repeat)


def phase(C,B,A,update,valid):
    C=np.asarray(C,np.int64);B=np.asarray(B,np.int64);A=np.asarray(A,np.int64)
    update=np.asarray(update,bool);valid=np.asarray(valid,bool)
    assert C.shape==B.shape==A.shape==update.shape==valid.shape==(50,)
    assert np.isin(C,[0,1]).all() and np.isin(B,[0,1]).all() and np.isin(A,[0,1]).all()
    N=int(valid.sum());e=int((valid[:-1]&valid[1:]).sum())
    halves=[valid&(np.arange(50)<25),valid&(np.arange(50)>=25)]
    counts=[int(mask.sum()) for mask in halves]
    if e==0 or min(counts)==0:return np.full(6,np.nan),N,e
    D=C*B
    def numbers(mask):
        n=int(mask.sum());d=int(D[mask].sum());a=int(A[mask].sum());m=int((D*A)[mask].sum())
        return n,d,a,m,n*m-d*a
    n1,d1,a1,m1,u1=numbers(halves[0]);n2,d2,a2,m2,u2=numbers(halves[1])
    nu,du,au,mu,uu=numbers(valid&update)
    old=numbers(valid)[-1]>0
    x=np.array([u1*n2+u2*n1>0,u2*n1*n1-u1*n2*n2>0,uu>0 if nu else False],float)
    return np.r_[x,np.repeat(float(old),3)],N,e


def market_features(prices):
    assert len(prices)==3
    arrays=[np.asarray(p,float) for p in prices]
    assert all(v.shape==arrays[0].shape for v in arrays) and arrays[0].ndim==2 and arrays[0].shape[1]==51
    assert all(not np.isinf(v).any() and (v[np.isfinite(v)]>0).all() for v in arrays)
    present=np.logical_and.reduce([np.isfinite(v) for v in arrays]);valid=present[:,:-1]&present[:,1:]
    result=np.full((len(arrays[0]),8),np.nan)
    for i in range(len(result)):
        C,Q,A=[v[i] for v in arrays]
        x,n,e=phase(C[1:]>C[:-1],Q[1:]<Q[:-1],A[1:]<A[:-1],Q[1:]!=Q[:-1],valid[i])
        result[i]=np.r_[x,n,e]
    return result


def validate_order(raw):
    stamp=pd.DatetimeIndex(pd.to_datetime(raw.begin,errors='raise'))
    assert stamp.is_monotonic_increasing and stamp.is_unique

def markets(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    refs=pd.read_csv(ROOT/'g006/checks/s16/sources.csv',keep_default_na=False).set_index(['end','instrument'])
    first=pd.read_csv(ROOT/'g006/sources/s16/sources.csv',keep_default_na=False).set_index(['end','instrument'])
    grids=[]
    for instrument in s16.INSTRUMENTS:
        path=s16.PEER/'moex_discovery/data/dataset_final/02_external/candles_10m'/(instrument+'.parquet')
        raw=s16.read_prefix(path,end);validate_order(raw);g=s16.grid(raw,end)
        stats=s16.market_summary(raw,g,end,instrument)
        for field in stats:
            if field in ('end','instrument'):continue
            assert stats[field]==refs.loc[(end,instrument),field],(end,instrument,field,'independent inventory')
            assert stats[field]==first.loc[(end,instrument),field],(end,instrument,field,'first inventory')
        if instrument in PAST_MARKETS:
            old_end,old_raw,old_grid=PAST_MARKETS[instrument]
            if end>=old_end:
                s16.nested(old_raw,raw,old_end)
                pd.testing.assert_frame_equal(old_grid,g[g.date<=old_end].reset_index(drop=True),check_exact=True)
            else:
                s16.nested(raw,old_raw,end)
                pd.testing.assert_frame_equal(g,old_grid[old_grid.date<=end].reset_index(drop=True),check_exact=True)
        if instrument not in PAST_MARKETS or end>=PAST_MARKETS[instrument][0]:PAST_MARKETS[instrument]=(end,raw,g)
        MARKETS.append(stats);grids.append(g)
    axis=pd.DatetimeIndex(sorted(set().union(*(set(g.date) for g in grids))))
    arrays=[s16.wide(g).reindex(axis).to_numpy() for g in grids]
    return pd.DataFrame(market_features(arrays),index=axis,columns=FIELDS)


def append(state,q):
    out=np.full((len(q),len(FIELDS)),np.nan);src_date=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in q.groupby('ticker').indices.items():
        tab=state[ticker];axis=pd.DatetimeIndex(tab.index);loc=axis.searchsorted(q.date.iloc[ix],side='left')-1
        valid=loc>=0;rows=ix[valid];src=loc[valid]
        assert (axis[src]<q.date.iloc[rows]).all()
        out[rows]=tab.to_numpy()[src];src_date[rows]=axis.to_numpy()[src]
    result=q.drop(columns=list(FIELDS)+['feature_source'],errors='ignore').copy()
    for i,c in enumerate(FIELDS):result[c]=out[:,i]
    result['feature_source']=src_date
    return result


def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    origin.EARLY_APPROVED=EARLY_APPROVED;origin.FINAL_APPROVED=FINAL_APPROVED
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1];external=markets(end)
    state={ticker:external.reindex(pd.DatetimeIndex(v.date)) for ticker,v in source.groupby('ticker')}
    STATES[id(raw)]=state
    for ticker,tab in state.items():
        digest=hashlib.sha256(pd.util.hash_pandas_object(tab.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.e.ge(1).sum()),state_sha=digest))
    return raw


def pairs(raw):return append(STATES[id(raw)],origin.pairs(raw))
def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))


def balanced(z,x):
    z=np.asarray(z,float);x=np.asarray(x,int)
    assert z.ndim==x.ndim==1 and len(z)==len(x) and len(z)>0
    assert np.isfinite(z).all() and (z>=0).all() and np.isin(x,[0,1]).all()
    counts=np.bincount(x,minlength=2);mean=float(np.mean(z));values=np.repeat(mean,2)
    if counts.all():
        product=int(counts[0])*int(counts[1]);w=product/(product+22*len(z))
        values=mean+w*(np.array([np.mean(z[x==i]) for i in (0,1)])-mean)
    if not np.any(z):values=np.ones(2)
    assert (values>0).all() and np.isfinite(values).all()
    return dict(counts=counts,mean=mean,values=values,beta=np.r_[counts,mean,values,values[1]-values[0]],contrast=values[1]-values[0])


def fit(p,cut):
    legacy=origin.earlier.legacy_fit(p,cut)
    z=previous.mature(p,cut).sort_values(['h','ticker','date']);jobs={};counts={}
    for h in H:
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)];n=len(own);counts[h,ticker]=n
            base=previous.clock.mass.payload(own)
            if base is None:continue
            level=base['c']+base['d'];ready=np.isfinite(own[list(FIELDS[:6])]).all(1)&own.e.ge(1)
            learn=own[ready];eligible=len(learn)
            job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={},eligible=eligible)
            jobs[h,ticker]=job
            if eligible>=22 and base['c']>0:
                r=learn.rv.to_numpy()/(learn.B.to_numpy()*level)
                for k in K:
                    P=balanced(r,learn[f'x{k}'].to_numpy());T=balanced(r,learn[f't{k}'].to_numpy())
                    V=dict(P,values=np.repeat(P['mean'] if np.any(r) else 1.,2),contrast=0.)
                    V['beta']=np.r_[P['counts'],P['mean'],V['values'],0.]
                    for name,v in [('P',P),('V',V),('T',T)]:job['co'][k,name]=v
            for (k,name),v in job['co'].items():
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=n,available=eligible,c=base['c'],d=base['d'],q=base['q'],residual=0.,prior=0.)
                rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)});COEF.append(rec)
    return legacy,jobs,counts


def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ready=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        good=np.isfinite(q[list(FIELDS[:6])].to_numpy(dtype=float)[ids]).all(1)&(q.e.to_numpy()[ids]>=1)
        selected=ids[good];targetF=F[good]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            ready[selected,j]=True
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                b=q[f't{k}' if name=='T' else f'x{k}'].to_numpy()[selected].astype(int)
                value=targetF*job['co'][k,name]['values'][b]
                dest[selected,j]=value;arg[selected,j,col]=np.log(value/targetF)
                assert np.isfinite(value).all() and (value>0).all()
    result=(P,D0,I0,T,V,ready)
    return result+(arg,) if details else result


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
                q=allq[allq.rv.gt(0)];P,D,I,T,V,ok,_=predict(q,model,True)
                rates=np.column_stack([q.B,D,I,P,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'))
                            beta=np.nan if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if job is None else job['eligible'],available=int(good.sum()),beta=beta,sign=np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY578',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('s16_sources',MARKETS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early578; two-prefix features exact; no evaluation reads',flush=True)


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
        V,*_=predict(q.iloc[idx],registered_model(period,cut));ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx]);ready[idx]=ok
        for i in idx[ok.all(1)]:COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cut))
    return X,ready
@lru_cache(None)
def forecasts(period,h,n=578):
    assert FINAL_APPROVED and n==578
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H578_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready578']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_578.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H578_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_578.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H578_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready578.to_numpy()
                wait(DATA/f'krug_578/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_578/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent578',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_578.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_578.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_578.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_578/CHANNELS.csv')
    anchor.metrics.old.RULES[578]=rules
    anchor.metrics.audit(578,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[578]=rules;anchor.core.binding.retained_baseline(578);anchor.metrics.old.rmse_comparison(578)
    for rule in rules:anchor.metrics.old.benchmark_tables(578,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_578/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_578.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_578.csv',index=False)
    pd.DataFrame(MARKETS).to_csv(ROOT/'proverka/S16_SOURCE_578.csv',index=False)
    print('PASS independent578 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K581_krug578.md').read_bytes()).hexdigest()=='fd12514690bd633b9e12fec1726c5c519eef366df84b88189606f0bea7647011'
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_578.md').exists()
        audit_final()
