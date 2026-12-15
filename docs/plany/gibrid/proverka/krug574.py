"""Independent K577. New mechanisms; no executor implementation imported."""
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
OUT=ROOT/'proverka/early_574'
STATES={};COEF=[];SOURCES=[]
FIELDS=('x5','x22','x63','window_B')


def signals(Y,J):
    Y=np.asarray(Y,float);J=np.asarray(J,float)
    assert Y.ndim==2 and Y.shape[1]==22 and Y.shape==J.shape
    assert np.isfinite(Y).all() and (Y>0).all()
    assert np.isfinite(J).all() and (J>=0).all() and (J<=Y).all()
    breadth=(np.count_nonzero(Y[:,11:]>Y[:,:11],axis=1)>=6).astype(int)
    order=np.argsort(-Y,axis=1,kind='stable')[:,:2]
    adjacent=(abs(order[:,0]-order[:,1])==1).astype(int)
    C=Y-J;pos=np.arange(1,23,dtype=float)
    js=np.sum(J,axis=1);cs=np.sum(C,axis=1);total=np.sum(Y,axis=1)
    numerator=np.sum(J*pos,axis=1)*cs-np.sum(C*pos,axis=1)*js
    late=((js>0)&(cs>0)&(numerator>1.e-12*22*total**2)).astype(int)
    return np.column_stack([breadth,adjacent,late])


def profile(source,ticker):
    dates=pd.DatetimeIndex(source.date)
    assert dates.is_unique and dates.is_monotonic_increasing
    out=pd.DataFrame(np.nan,index=dates,columns=FIELDS)
    if len(dates)<22:return out
    y=source.rv.to_numpy(float);j=source.jump.to_numpy(float)
    wy=np.lib.stride_tricks.sliding_window_view(y,22)
    wj=np.lib.stride_tricks.sliding_window_view(j,22)
    valid=np.isfinite(wy).all(1)&(wy>0).all(1)
    if ticker=='IRAO':valid&=~np.lib.stride_tricks.sliding_window_view(dates==BAD,22).any(1)
    assert np.isfinite(wj[valid]).all(), 'Missing A558 J on full positive source history'
    values=signals(wy[valid],wj[valid]);at=np.flatnonzero(valid)+21
    out.iloc[at,:3]=values;out.iloc[at,3]=wy[valid].mean(1)
    return out


def append(states,q):
    out=np.full((len(q),4),np.nan);source_date=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in q.groupby('ticker').indices.items():
        tab=states[ticker];axis=pd.DatetimeIndex(tab.index)
        loc=axis.searchsorted(q.date.iloc[ix],side='left')-1
        valid=loc>=0;rows=ix[valid];src=loc[valid]
        assert (axis[src]<q.date.iloc[rows]).all()
        out[rows]=tab.to_numpy()[src];source_date[rows]=axis.to_numpy()[src]
    result=q.drop(columns=list(FIELDS)+['feature_source'],errors='ignore').copy()
    for i,c in enumerate(FIELDS):result[c]=out[:,i]
    result['feature_source']=source_date
    if 'B' in q:
        ready=q.B.gt(0).to_numpy();assert np.isfinite(out[ready]).all()
        np.testing.assert_allclose(q.B.to_numpy()[ready],out[ready,3],atol=1.e-14,rtol=1.e-12)
    return result


def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    origin.EARLY_APPROVED=EARLY_APPROVED;origin.FINAL_APPROVED=FINAL_APPROVED
    raw=origin.read_raw(end);source=origin.STATES[id(raw)][1]
    state={ticker:profile(sub,ticker) for ticker,sub in source.groupby('ticker')}
    STATES[id(raw)]=state
    for ticker,tab in state.items():
        digest=hashlib.sha256(pd.util.hash_pandas_object(tab.reset_index(names='date'),index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.x5.notna().sum()),state_sha=digest))
    return raw


def pairs(raw):return append(STATES[id(raw)],origin.pairs(raw))
def attach(raw,q):return append(STATES[id(raw)],origin.attach(raw,q))


def balanced(z,x,mask=None):
    z=np.asarray(z,float);x=np.asarray(x,int)
    if mask is None:mask=np.ones(len(x),bool)
    z=z[mask];x=x[mask]
    assert np.isfinite(z).all() and np.isin(x,[0,1]).all()
    count=np.bincount(x,minlength=2)
    if len(z)==0:return 0.,np.zeros(2),count,0.
    mean=float(np.mean(z))
    if not count.all():return mean,np.repeat(mean,2),count,0.
    weight=int(count[0])*int(count[1])/(int(count[0])*int(count[1])+22*int(sum(count)))
    center=np.array([np.mean(z[x==i]) for i in range(2)])
    return mean,mean+weight*(center-mean),count,weight


def moments(y,F,B,x):
    y=np.asarray(y,float);F=np.asarray(F,float);B=np.asarray(B,float);x=np.asarray(x,int)
    assert len(y)>=22 and len(y)==len(F)==len(B)==len(x)
    assert np.isfinite(np.r_[y,F,B]).all() and (y>=0).all() and (F>0).all() and (B>0).all()
    assert np.isin(x,[0,1]).all()
    order=(9*len(y)+9)//10
    fixed=float(np.sort(y)[order-1])
    if fixed==0:fixed=float(np.median(B))
    assert fixed>0
    R=y/F;meanR,V,counts,w=balanced(R,x)
    result={}
    for moving in (False,True):
        U=B if moving else fixed
        high=y>U;C=np.minimum(y,U)/F;E=np.maximum(y-U,0.)/F
        c,Cstar,_,_=balanced(C,x);q,Hstar,_,_=balanced(high.astype(float),x)
        e,Estar,events,we=balanced(E,x,high)
        assert (Hstar>=0).all() and (Hstar<=1).all()
        for k,values in [(5,c+Hstar*e),(22,c+q*Estar),(63,Cstar+q*e)]:
            if not np.any(y):values=np.ones(2)
            assert np.isfinite(values).all() and (values>0).all()
            beta=np.r_[0. if moving else fixed,counts,events,c,q,e,Hstar,Estar,Cstar,values,values[1]-values[0]]
            assert len(beta)==17
            co=dict(U=fixed,counts=counts,events=events,c=c,q=q,e=e,p=Hstar.copy() if k==5 else np.repeat(q,2),values=values,beta=beta,contrast=beta[-1],weight=w,event_weight=we)
            result[k,'T' if moving else 'P']=co
            if not moving:
                v=V if np.any(y) else np.ones(2)
                bv=np.r_[beta[:14],v,v[1]-v[0]]
                result[k,'V']=dict(co,values=v,beta=bv,contrast=bv[-1])
    return result

def fit(p,cut):
    legacy=origin.earlier.legacy_fit(p,cut)
    z=previous.mature(p,cut).sort_values(['h','ticker','date']);jobs={};counts={}
    for h in H:
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)];n=len(own);counts[h,ticker]=n
            base=previous.clock.mass.payload(own)
            if base is None:continue
            level=base['c']+base['d'];F=own.B.to_numpy()*level
            assert np.isfinite(own[['x5']]).all().all()
            job=dict(n=n,c=base['c'],d=base['d'],q=base['q'],level=level,co={})
            jobs[h,ticker]=job
            if base['c']>0:
                job['co']=moments(own.rv.to_numpy(),F,own.B.to_numpy(),own.x5.to_numpy())
            for (k,name),v in job['co'].items():
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=ticker,k=k,model=name,n=n,available=n,c=base['c'],d=base['d'],q=base['q'],residual=0.,prior=0.)
                rec.update({f'b{j}':v['beta'][j] if j<len(v['beta']) else np.nan for j in range(17)})
                COEF.append(rec)
    return legacy,jobs,counts


def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=origin.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ready=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key]
        F=q.B.to_numpy()[ids]*job['level'];I0[ids]=F;P[ids]=T[ids]=V[ids]=F[:,None]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            x=q['x5'].to_numpy()[ids]
            assert np.isin(x,[0,1]).all()
            b=x.astype(int)
            ready[ids,j]=True
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                value=job['co'][k,name]['values'][b]
                value=value*F
                dest[ids,j]=value;arg[ids,j,col]=np.log(value/F)
                assert np.isfinite(value).all() and (value>0).all()
    result=(P,D0,I0,T,V,ready)
    return result+(arg,) if details else result


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];parts=[];diagnostics=[];calibration=[];prefix=None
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
                # Fixed-threshold Brier on all supported rows, including zero Y.
                for j,k in enumerate(K):
                    probabilities=[];constants=[];events=[]
                    for (hh,ticker),job in model[1].items():
                        co=job['co'].get((k,'P'))
                        if hh!=h or co is None:continue
                        eligible=allq.ticker.eq(ticker)&allq.B.gt(0)&allq.x5.isin([0,1])
                        sub=allq[eligible]
                        probabilities.extend(co['p'][sub.x5.to_numpy(int)])
                        constants.extend(np.repeat(co['q'],len(sub)))
                        events.extend(sub.rv.to_numpy()>co['U'])
                    probability=np.asarray(probabilities);constant=np.asarray(constants);high=np.asarray(events,float)
                    rec=dict(branch=branch,block=block,h=h,k=k,n=len(high),high=int(high.sum()))
                    for col,value in [('p',probability),('q',constant),('brier',(probability-high)**2),('brier_t',(constant-high)**2)]:rec[col]=float(value.mean()) if len(value) else np.nan
                    calibration.append(rec)
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AP,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for ticker in TICKERS:
                        own=allq.ticker.eq(ticker).to_numpy();job=model[1].get((h,ticker))
                        for j,k in enumerate(K):
                            good=own&Aok[:,j];co=None if job is None else job['co'].get((k,'P'))
                            beta=np.nan if co is None else co['contrast']
                            rec=dict(branch=branch,h=h,ticker=ticker,k=k,n=model[2][h,ticker],eligible=0 if co is None else job['n'],available=int(good.sum()),beta=beta,sign=np.sign(beta))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:rec[name]=int((good&(abs(np.log(AP[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                rec['outer_'+name]=0;rec['max_'+name]=float(np.max(abs(fl[good,j,col]),initial=0))
                            diagnostics.append(rec)
            print('EARLY574',branch,block,flush=True)
    val=pd.DataFrame(validation);co=pd.DataFrame(COEF).drop_duplicates()
    for name,table in [('validation',val),('unbounded',val[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('decomposition',parts),('diagnostics',diagnostics),('coef',co),('sources',SOURCES),('calibration',calibration)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early574; two-prefix features exact; no evaluation reads',flush=True)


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
def forecasts(period,h,n=574):
    assert FINAL_APPROVED and n==574
    base=anchor.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H574_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready574']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_574.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H574_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_574.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H574_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready574.to_numpy()
                wait(DATA/f'krug_574/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_574/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent574',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_574.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_574.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_574.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_574/CHANNELS.csv')
    anchor.metrics.old.RULES[574]=rules
    anchor.metrics.audit(574,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    anchor.core.binding.RULES[574]=rules;anchor.core.binding.retained_baseline(574);anchor.metrics.old.rmse_comparison(574)
    for rule in rules:anchor.metrics.old.benchmark_tables(574,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_574/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_574.csv',index=False)
    pd.DataFrame(origin.SOURCES).to_csv(ROOT/'proverka/A558_SOURCE_574.csv',index=False)
    print('PASS independent574 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    assert args.early_approved != args.final_approved
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K577_krug574.md').read_bytes()).hexdigest()=='171c9414f6e2930248dcf997c17b2534a8594f69397aa02b7d2e6b32a389b3fc'
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_574.md').exists()
        audit_final()
