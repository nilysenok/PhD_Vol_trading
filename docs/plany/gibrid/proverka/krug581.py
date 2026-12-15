"""Independent K584, new 17-stock rank coupling; no author implementation."""
from math import fsum
import argparse,hashlib,subprocess
import numpy as np
import pandas as pd
import krug558 as origin
import krug572 as previous
from krug572 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_581'
STATES={};COEF=[];SOURCES=[];BAR_SOURCES=[];PAST_BARS={}
FIELDS=('x5','x22','x63','t5','t22','t63','N1','N2')
import solver581 as solver
LOADINGS={};LOAD_ROWS=[];SOLUTIONS=[]
CARD_SHA=hashlib.sha256(subprocess.check_output(['git','show','ffa62e11d:docs/plany/gibrid/kartochki/K584_krug581.md'],cwd=ROOT)).hexdigest()


def rank_amplitudes(q):
    q=np.asarray(q,np.int64)
    assert q.ndim==2 and q.shape[1]==17 and (q>=0).all()
    less=(q[:,None,:]<q[None,:,:]).sum(axis=0)
    equal=(q[:,None,:]==q[None,:,:]).sum(axis=0)
    ranks=2*less+equal+1
    ranks[q==0]=0
    return ranks.astype(np.int64)


def cross_bit(L,M,phase):
    # Python integers avoid any silent overflow; prices never enter this sum.
    sums=[];counts=[]
    for mask in phase:
        l=[int(a) for a in L[mask]];m=[int(a) for a in M[mask]];n=len(l)
        counts.append(n);sums.append(n*sum(a*b for a,b in zip(l,m))-sum(l)*sum(m))
    return int(counts[1]*sums[0]+counts[0]*sums[1]>0)


def stock_features(price):
    price=np.asarray(price,float)
    assert price.ndim==3 and price.shape[1:]==(51,17)
    assert not np.isinf(price).any() and (price[np.isfinite(price)]>0).all()
    out=np.full((price.shape[0],17,len(FIELDS)),np.nan)
    good=np.isfinite(price).all(axis=2);available=good[:,1:]&good[:,:-1]
    for day,valid in enumerate(available):
        masks=[valid&(np.arange(50)<25),valid&(np.arange(50)>=25)]
        nn=[int(m.sum()) for m in masks];out[day,:,-2:]=nn
        if min(nn)<2:continue
        rr=np.full((50,17),0.);rr[valid]=np.log(price[day,1:][valid]/price[day,:-1][valid])
        q=np.rint(1.e8*np.abs(rr[valid]))
        assert np.isfinite(q).all() and (q<np.iinfo(np.int64).max).all()
        rank=np.zeros((50,17),np.int64)
        for mask in masks:rank[mask]=rank_amplitudes(np.rint(1.e8*np.abs(rr[mask])).astype(np.int64))
        low=rank*(rr<0);positive=rank*(rr>0);signed=positive-low
        for i in range(17):
            peers=np.arange(17)!=i
            x1=cross_bit(low[:,i],low[:,peers].sum(1),masks)
            x2=cross_bit(low[:,i],positive[:,peers].sum(1),masks)
            x3=cross_bit(rank[:,i],rank[:,peers].sum(1),masks)
            tt=cross_bit(signed[:,i],signed[:,peers].sum(1),masks)
            out[day,i,:6]=[x1,x2,x3,tt,tt,tt]
    return out


def price_grid(rows,axis):
    stamp=pd.DatetimeIndex(rows.timestamp)
    assert stamp.is_unique and stamp.is_monotonic_increasing and not stamp.hasnans
    close=rows.close.to_numpy(float)
    assert np.isfinite(close).all() and (close>0).all()
    day=stamp.normalize();minute=(stamp-day).total_seconds().to_numpy()/60
    mask=np.isin(minute,np.arange(600,1101,10))
    grid=pd.DataFrame(dict(date=day[mask],minute=minute[mask].astype(int),close=close[mask])).pivot(index='date',columns='minute',values='close')
    return grid.reindex(index=axis,columns=np.arange(600,1101,10)).to_numpy()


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
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    axis=pd.DatetimeIndex(sorted(source.date.unique()));cube=np.full((len(axis),51,17),np.nan)
    for j,ticker in enumerate(TICKERS):
        path=origin.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(ticker+'.parquet')
        bars=origin.audit.read(path,['timestamp','open','close'],end)
        digest=origin.audit.sha(bars);assert len(bars)==refs.loc[ticker,'rows'] and digest==refs.loc[ticker,'sha256']
        if ticker in PAST_BARS:
            old_end,old=PAST_BARS[ticker]
            if end>=old_end:pd.testing.assert_frame_equal(old,bars[bars.timestamp<pd.Timestamp(old_end)+pd.Timedelta(days=1)].reset_index(drop=True),check_exact=True)
        PAST_BARS[ticker]=(end,bars)
        BAR_SOURCES.append(dict(end=end,ticker=ticker,rows=len(bars),sha256=digest))
        cube[:,:,j]=price_grid(bars,axis)
    all_states=stock_features(cube);state={}
    for j,ticker in enumerate(TICKERS):
        dates=pd.DatetimeIndex(source.loc[source.ticker.eq(ticker),'date'])
        state[ticker]=pd.DataFrame(all_states[:,j],index=axis,columns=FIELDS).reindex(dates)
        tab=state[ticker];digest=hashlib.sha256(pd.util.hash_pandas_object(tab.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.x5.notna().sum()),state_sha=digest))
    STATES[id(raw)]=state
    return raw


def fixed_loadings(raw):
    # Query dates only; neither B nor Y enters this prehistory.
    q=raw.loc[raw.date.lt(START),['ticker','date']].drop_duplicates().copy()
    q=append(STATES[id(raw)],q)
    rows={}
    for t in TICKERS:
        own=q[q.ticker.eq(t)]
        ready=np.isfinite(own[['x5','t5']].to_numpy(dtype=float)).all(1)&own.N1.ge(2)&own.N2.ge(2)
        n=int(ready.sum());total=int(own.loc[ready,'t5'].sum())
        rows[t]=dict(N=n,total=total,e=(11+total)/(22+n))
    center=fsum(v['e'] for v in rows.values())/len(TICKERS)
    for value in rows.values():value['z']=value['e']-center
    return rows

def pairs(raw):
    out=append(STATES[id(raw)],origin.pairs(raw))
    loads=fixed_loadings(raw);LOADINGS[id(raw)]=loads
    out.attrs['loadings']=loads
    for t,v in loads.items():LOAD_ROWS.append(dict(prefix=str(raw.date.max().date()),ticker=t,**v))
    return out

def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))

def weighted_moments(pack):
    # pack keyed by (h,ticker), selected J before defining the date measure.
    keys=sorted(pack);frames=[]
    for j,key in enumerate(keys):
        part=pack[key][['ticker','tp','h','rv','B']].copy();part['task']=j;part['R']=part.rv/part.B
        part['x']=pack[key].x5.to_numpy(int);frames.append(part)
    if not frames:return keys,np.empty((0,2)),np.empty((0,2)),None
    rows=pd.concat(frames,ignore_index=True)
    names=rows.groupby('tp').ticker.transform('nunique').to_numpy(float)
    horizons=rows.groupby(['tp','ticker']).h.transform('size').to_numpy(float)
    assert not rows.duplicated(['tp','ticker','h']).any()
    rows['weight']=(1/names)/horizons
    W=np.zeros((len(keys),2));A=W.copy()
    for (j,x),block in rows.groupby(['task','x']):
        W[j,x]=fsum(block.weight);A[j,x]=fsum(block.weight*block.R)
    return keys,W,A,rows

def fit(p,cut):
    loads=p.attrs['loadings'];assert set(loads)==set(TICKERS)
    legacy=origin.earlier.legacy_fit(p,cut)
    z=previous.mature(p,cut).sort_values(['h','ticker','date']);jobs={};counts={};pack={}
    for h in H:
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)];n=len(own);counts[h,ticker]=n
            base=previous.clock.mass.payload(own)
            if base is None:continue
            level=base['c']+base['d'];ready=np.isfinite(own[['x5','t5']].to_numpy(dtype=float)).all(1)&own.N1.ge(2)&own.N2.ge(2)
            learn=own[ready];eligible=len(learn)
            job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={},eligible=eligible);jobs[h,ticker]=job
            if eligible>=22 and base['c']>0 and learn.x5.nunique()==2:
                sample=learn.copy();sample['B']=sample.B*level;pack[h,ticker]=sample
    keys,W,A,rows=weighted_moments(pack)
    if keys:
        center=W[:,1]/W.sum(1);loadz={t:v['z'] for t,v in loads.items()}
        solutions={}
        for mode in ('T','V','P5','P22','P63'):
            theta,check=solver.solve(keys,loadz,W,A,mode);solutions[mode]=theta
            SOLUTIONS.append(dict(cut=str(pd.Timestamp(cut).date()),mode=mode,tasks=len(keys),**check))
        for j,key in enumerate(keys):
            h,t=key;job=jobs[key]
            for k in K:
                for name in ('P','T','V'):
                    mode=f'P{k}' if name=='P' else name;theta=solutions[mode][j];p1=center[j]
                    values=np.exp((np.arange(2)-p1)*theta)
                    beta=np.r_[loads[t]['N'],loads[t]['total'],loads[t]['z'],W[j],A[j],p1,values,theta]
                    assert len(beta)==11
                    job['co'][k,name]=dict(beta=beta,values=values,contrast=theta,theta=theta,p=p1)
    for (h,ticker),job in jobs.items():
        for (k,name),v in job['co'].items():
            rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=job['n'],available=job['eligible'],c=job['c'],d=job['d'],q=job['q'],residual=0.,prior=0.)
            rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)});COEF.append(rec)
    return legacy,jobs,counts

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ready=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        good=np.isfinite(q[['x5','t5']].to_numpy(dtype=float)[ids]).all(1)&q.N1.to_numpy()[ids].__ge__(2)&q.N2.to_numpy()[ids].__ge__(2)
        selected=ids[good];targetF=F[good]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            ready[selected,j]=True;state=q.x5.to_numpy()[selected].astype(int)
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                value=targetF*job['co'][k,name]['values'][state]
                dest[selected,j]=value;arg[selected,j,col]=(state-job['co'][k,name]['p'])*job['co'][k,name]['theta']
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
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if job is None else job['eligible'],available=int(good.sum()),beta=beta,sign=0. if abs(beta)<=1e-12 else np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY581',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('bar_sources',BAR_SOURCES),('loadings',LOAD_ROWS),('solutions',SOLUTIONS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early581; two-prefix features exact; no evaluation reads',flush=True)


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
def forecasts(period,h,n=581):
    assert FINAL_APPROVED and n==581
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H581_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready581']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_581.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H581_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_581.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H581_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready581.to_numpy()
                wait(DATA/f'krug_581/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_581/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent581',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_581.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_581.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_581.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_581/CHANNELS.csv')
    anchor.metrics.old.RULES[581]=rules
    anchor.metrics.audit(581,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[581]=rules;anchor.core.binding.retained_baseline(581);anchor.metrics.old.rmse_comparison(581)
    for rule in rules:anchor.metrics.old.benchmark_tables(581,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_581/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_581.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_581.csv',index=False)
    pd.DataFrame(BAR_SOURCES).to_csv(ROOT/'proverka/BAR_SOURCE_581.csv',index=False)
    pd.DataFrame(LOAD_ROWS).to_csv(ROOT/'proverka/LOADINGS_581.csv',index=False)
    pd.DataFrame(SOLUTIONS).to_csv(ROOT/'proverka/SOLUTIONS_581.csv',index=False)
    print('PASS independent581 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K584_krug581.md').read_bytes()).hexdigest()==CARD_SHA
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_581.md').exists()
        audit_final()
