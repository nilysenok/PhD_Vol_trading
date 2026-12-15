"""Independent K568: data gates remain closed until the owner's stage signal."""
import argparse
import math
import numpy as np
import pandas as pd
import krug564 as previous_round
from krug564 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,old,previous_audit
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_565'
COMMON=tuple(f'match_{i}' for i in range(6))
ADDITIONAL={5:(),22:tuple(f'opposite_{i}' for i in range(4)),63:tuple(f'recovery_{i}' for i in range(4))}
WK={k:old.W+COMMON+ADDITIONAL[k] for k in K}
COLS=old.W+COMMON+ADDITIONAL[22]+ADDITIONAL[63]+tuple(c for k in K for c in (f'x{k}',f't{k}'))
STATES={};COEF=[];SOURCES=[]
FIELDS=['timestamp','open','high','low','close','volume']


def ratio(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b>0)


def matching(e,u,current_e,current_u):
    """Last axis is the chronological 22-date slot history, holes retained."""
    valid=np.isfinite(e)&np.isfinite(u)&(u>0)
    n=valid.sum(-1)
    h=np.sum(valid&(e<current_e[...,None]),axis=-1)+.5*np.sum(valid&(e==current_e[...,None]),axis=-1)
    ranks=np.sum(valid[...,None,:]&(e[...,None,:]<e[...,:,None]),axis=-1)+.5*np.sum(valid[...,None,:]&(e[...,None,:]==e[...,:,None]),axis=-1)
    distance=np.where(valid,abs(ranks-h[...,None]),np.inf)
    ordered=np.partition(distance,[3,4],axis=-1)
    cutoff=np.where(n<=16,ordered[...,3],ordered[...,4])
    selected=valid&(distance<=cutoff[...,None])
    count=selected.sum(-1)
    x=ratio(np.where(selected,np.sign(u-current_u[...,None]),0.).sum(-1),count)
    w=ratio(np.where(valid,np.sign(u-current_u[...,None]),0.).sum(-1),n)
    rank=valid.cumsum(-1)-1
    order=np.argsort(np.where(valid,np.arange(e.shape[-1]),e.shape[-1]),axis=-1,kind='stable')
    successor=np.take_along_axis(order,(rank+1)%np.maximum(n[...,None],1),axis=-1)
    shifted=np.take_along_axis(u,successor,axis=-1)
    control=ratio(np.where(selected,np.sign(shifted-current_u[...,None]),0.).sum(-1),count)
    return n,ratio(h,n),w,x,control,selected


def summarize(n,a,w,x,t,r,energy,valid):
    """Pure daily reductions; no regression/labels enter the slot construction."""
    m=valid.sum(1);day=m>=24
    def mean(v):return ratio(np.where(valid,v,0.).sum(1),m)
    base=np.column_stack([m/51,mean(n/22),mean(a),mean(w),mean((r==0).astype(float)),mean(np.sign(r))])
    out=pd.DataFrame(np.nan,index=np.arange(len(n)),columns=COLS[len(old.W):])
    out.loc[day,list(COMMON)]=base[day]
    out.loc[day,['x5','t5']]=np.column_stack([mean(x),mean(t)])[day]
    pairs=np.zeros(len(n));sx=np.zeros(len(n));st=np.zeros(len(n));sw=np.zeros(len(n))
    for high in (False,True):
        neg=valid&(r<0)&((a>.5)==high);pos=valid&(r>0)&((a>.5)==high)
        nneg,npos=neg.sum(1),pos.sum(1);pairs+=nneg*npos
        for values,total in ((x,sx),(t,st),(w,sw)):
            total+=np.where(neg,values,0.).sum(1)*npos-np.where(pos,values,0.).sum(1)*nneg
    ok=day&(pairs>0)
    negative=ratio(np.where(valid&(r<0),energy,0.).sum(1),np.where(valid,energy,0.).sum(1))
    controls=np.column_stack([mean(x),ratio(sw,pairs),negative,ratio(pairs,m*m)])
    out.loc[ok,list(ADDITIONAL[22])+['x22','t22']]=np.column_stack([controls,ratio(sx,pairs),ratio(st,pairs)])[ok]
    triple=valid[:,:-2]&valid[:,1:-1]&valid[:,2:];count=triple.sum(1)
    def chain(v):return ratio(np.where(triple,np.maximum(v[:,:-2],0.)*(v[:,1:-1]-v[:,2:]),0.).sum(1),count)
    drift=ratio(np.where(triple,a[:,:-2]*(a[:,1:-1]-a[:,2:]),0.).sum(1),count)
    ok=day&(count>0)
    out.loc[ok,list(ADDITIONAL[63])+['x63','t63']]=np.column_stack([mean(x),chain(w),drift,count/49.,chain(x),chain(t)])[ok]
    return out


def features(bars,dates,ticker):
    t=pd.DatetimeIndex(bars.timestamp);quotes=bars[FIELDS[1:]].to_numpy(float)
    assert t.is_unique and t.is_monotonic_increasing and not t.hasnans
    assert dates.is_unique and dates.is_monotonic_increasing
    assert np.isfinite(quotes).all() and (bars[['open','high','low','close']]>0).all().all() and bars.volume.ge(0).all()
    assert (bars.high>=bars.low).all() and (bars.open>=bars.low).all() and (bars.open<=bars.high).all() and (bars.close>=bars.low).all() and (bars.close<=bars.high).all()
    times=(dates.to_numpy()[:,None]+pd.to_timedelta(600+10*np.arange(51),unit='min').to_numpy()).ravel()
    table=bars.set_index('timestamp').reindex(times)
    op,cl,vol=[table[c].to_numpy().reshape(len(dates),51) for c in ('open','close','volume')]
    turnover=cl*vol;returns=np.log(cl/op);energy=returns*returns
    usable=np.isfinite(turnover)&(vol>0)
    E=np.where(usable,energy,np.nan);U=np.where(usable,turnover,np.nan)
    pad=lambda a:np.vstack([np.full((22,51),np.nan),a])
    history_e=np.lib.stride_tricks.sliding_window_view(pad(E),22,axis=0)[:len(dates)]
    history_u=np.lib.stride_tricks.sliding_window_view(pad(U),22,axis=0)[:len(dates)]
    hist_dates=np.r_[np.full(22,np.datetime64('NaT','ns')),dates.to_numpy()]
    hist_dates=np.lib.stride_tricks.sliding_window_view(hist_dates,22)[:len(dates)]
    result=[]
    for start in range(0,len(dates),32):
        stop=min(start+32,len(dates));he=history_e[start:stop];hu=history_u[start:stop]
        if ticker=='IRAO':
            mask=(dates.to_numpy()[start:stop,None]<=BAD.to_datetime64())|(hist_dates[start:stop]>BAD.to_datetime64())
            he=np.where(mask[:,None,:],he,np.nan);hu=np.where(mask[:,None,:],hu,np.nan)
        n,a,w,x,control,_=matching(he,hu,energy[start:stop],turnover[start:stop])
        good=usable[start:stop]&(n>=11)
        if ticker=='IRAO':good &= dates.to_numpy()[start:stop,None]!=BAD.to_datetime64()
        result.append(summarize(n,a,w,x,control,returns[start:stop],energy[start:stop],good))
    output=pd.concat(result,ignore_index=True) if result else pd.DataFrame(columns=COLS[len(old.W):])
    output.index=dates
    return output


def read_raw(end):
    assert EARLY_APPROVED != FINAL_APPROVED,'No data access before the stage signal'
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    references=pd.read_csv(ROOT/'deep_530/sources.csv').query('end==@end').set_index('ticker')
    profiles={}
    for name in TICKERS:
        file=old.prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        t=old.prev.audit.read(file,FIELDS,end)
        norm=t.astype({k:'float64' for k in FIELDS[1:]}).copy();norm.timestamp=norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name);norm=norm.sort_values('timestamp').reset_index(drop=True)
        digest=old.prev.audit.sha(norm);record=references.loc[name]
        assert len(norm)==record.rows and digest==record.sha256
        SOURCES.append(dict(end=end,ticker=name,rows=len(norm),sha256=digest))
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        profiles[name]=features(norm,dates,name)
    STATES[id(raw)]=profiles
    return raw

def enrich(raw,p):
    names=COLS[len(old.W):]
    res=np.full((len(p),len(names)),np.nan)
    for t,ix in p.groupby('ticker').indices.items():
        tab=STATES[id(raw)][t]
        dates=pd.DatetimeIndex(p.date.iloc[ix])
        u=tab.index.searchsorted(dates,side='left')-1
        good=u>=0
        assert (tab.index[u[good]]<dates[good]).all()
        res[ix[good]]=tab[list(names)].to_numpy()[u[good]]
    return pd.concat([p.drop(columns=list(names),errors='ignore'),pd.DataFrame(res,columns=names,index=p.index)],axis=1)

def pairs(raw):return enrich(raw,old.pairs(raw))
def attach(raw,q):return enrich(raw,old.attach(raw,q))

def build(v,job,k):
    cols=list(WK[k])+[f'x{k}',f't{k}']
    use=v[np.isfinite(v[cols]).all(1)]
    job['available'][k]=len(use)
    if len(use)<22 or job['c']<=0:return None
    r=(use.rv.to_numpy()/use.B.to_numpy())/(job['c']+job['d'])
    w=(1+r)/2;z=(r-1)/(1+r)
    return dict(w=w,z=z,source=use[cols].to_numpy())

def fit(p,cut):
    base=old.prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);jobs={};counts={}
    for (h,t),v in z.groupby(['h','ticker']):
        counts[h,t]=len(v)
        job=old.payload(v)
        if job is None:continue
        job.update(co={},available={},data={});jobs[h,t]=job
        for k in K:
            info=build(v,job,k);job['data'][k]=info
            if info is None:continue
            for name in 'PVT':
                table=info['source'];cols=list(range(table.shape[1]-2))
                if name!='V':cols.append(-2 if name=='P' else -1)
                X,param=old.prev.design(table[:,cols])
                M=np.einsum('ij,ik->jk',X,X*info['w'][:,None]);b=np.einsum('ij,i->j',X,info['w']*info['z'])
                beta,err=previous_audit.solve(M,b,0.)
                job['co'][k,name]=(param,beta,err,0.)
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=0.)
                rec.update({f'b{j}':a for j,a in enumerate(beta)});COEF.append(rec)
    return base,jobs,counts

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=old.prev.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();I0=D0.copy();ok=np.zeros_like(P,dtype=bool);arg=np.zeros((len(q),3,3))
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key];c,d=job['c'],job['d'];B=q.B.to_numpy()[ids]
        I0[ids]=B*(c+d);P[ids]=T[ids]=V[ids]=I0[ids,None]
        for j,k in enumerate(K):
            if (k,'P') not in job['co']:continue
            columns=list(WK[k])+[f'x{k}',f't{k}'];x=q[columns].to_numpy()[ids];good=np.isfinite(x).all(1);ii=ids[good]
            ok[ii,j]=True
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                cols=list(range(x.shape[1]-2))
                if name!='V':cols.append(-2 if name=='P' else -1)
                param,beta,_,_=job['co'][k,name]
                Z=old.prev.design(x[good][:,cols],param)[0]
                a=np.einsum('ij,j->i',Z,beta);arg[ii,j,col]=a
                dest[ii,j]=I0[ii]*np.exp(2*np.arcsinh(a))
                assert np.isfinite(dest[ii,j]).all() and (dest[ii,j]>0).all()
    result=(P,D0,I0,T,V,ok)
    return result+(arg,) if details else result

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);rows=[];parts=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        cuts=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in cuts:
            model=fit(p,start);query=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=query[query.h.eq(h)];q=allq[allq.rv.gt(0)];X,D0,I0,T,V,ok=predict(q,model)
                rates=np.column_stack([q.B,D0,I0,X,T,V]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    AX,AD,AI,AT,AV,Aok,fl=predict(allq,model,True)
                    for t in TICKERS:
                        own=allq.ticker.eq(t).to_numpy();job=model[1].get((h,t))
                        for j,k in enumerate(K):
                            active=own&Aok[:,j];coeff=np.nan if job is None or (k,'P') not in job['co'] else job['co'][k,'P'][1][-1]
                            rec=dict(branch=branch,h=h,ticker=t,k=k,n=model[2][h,t],eligible=0 if job is None else job['available'][k],available=int(active.sum()),beta=coeff,sign=np.sign(coeff))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:
                                rec[name]=int((active&(abs(np.log(AX[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                u=abs(fl[active,j,col])
                                rec['outer_'+name]=int((u>=1).sum())
                                rec['max_'+name]=float(np.max(u,initial=0))
                            diagnostics.append(rec)
            print('EARLY565',branch,block,flush=True)
    pd.DataFrame([dict(branch=r['branch'],block=r['block'],h=r['h'],k=r['k'],loss=r['unbounded']) for r in rows]).to_csv(OUT/'unbounded.csv',index=False)
    for name,value in [('validation',rows),('decomposition',parts),('diagnostics',diagnostics),('coef',COEF),('sources',SOURCES)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)

# Final harness uses only independently implemented older metric and D0 auditors.
from functools import lru_cache
INPUTS=old.INPUTS;CLOCK_SOURCES=old.CLOCK_SOURCES;COMPONENT_SOURCES=old.COMPONENT_SOURCES
COVER=[];FAIL=[];NUMERICAL=[];BASE='H152_P22'
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end);return raw,pairs(raw)
@lru_cache(None)
def registered_model(period,cut):
    model=fit(final_history(period)[1],cut)
    for job in model[1].values():
        for key in ('data','z','D','positive'):job.pop(key,None)
    return model
def levels(raw,p,query,U,period):
    q=attach(raw,old.control.features(raw,query[['ticker','date','h']]))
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
def forecasts(period,h,n=565):
    assert FINAL_APPROVED and n==565
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H565_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready565']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_565.csv').exists()
    global previous
    previous=old.load('krug507');rules=('P5','P22','P63')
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H565_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_565.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H565_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready565.to_numpy()
                wait(DATA/f'krug_565/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_565/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent565',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_565.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_565.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_565.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_565/CHANNELS.csv')
    previous.metrics.old.RULES[565]=rules
    previous.metrics.audit(565,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[565]=rules;previous.core.binding.retained_baseline(565);previous.metrics.old.rmse_comparison(565)
    for rule in rules:previous.metrics.old.benchmark_tables(565,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_565/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_565.csv',index=False)
    print('PASS independent565 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
