"""K554 independent gated fixed-size actions and conditional timing."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug549 as prior
from krug549 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,standard,standardize
from krug530 import audit as raw_audit,FIELDS
OUT=ROOT/'proverka/early_551'
EARLY_APPROVED=False
FINAL_APPROVED=False
INTRA={}
FLOW_SOURCES=[]
FIELDS551=['p551','q551','L551','O551']
BSTEP=np.array([0.,np.log(1.2),-np.log(1.2)])
BASE='H152_P22'
NUMERICAL=[]


def half_flow(op,cl,vol):
    good=np.isfinite(op)&np.isfinite(cl)&np.isfinite(vol)&(op>0)&(cl>0)&(vol>=0)
    v=np.full(op.shape,np.nan);e=v.copy()
    v[good]=cl[good]*vol[good];e[good]=np.log(cl[good]/op[good])**2
    first=np.arange(25);last=first+26
    pair=good[:,first]&good[:,last]
    result=np.full((len(op),4),np.nan)
    for i in np.flatnonzero(pair.sum(axis=1)>=12):
        mask=pair[i];a=v[i,first][mask];b=v[i,last][mask];x=e[i,first][mask];y=e[i,last][mask]
        total=np.sum(a)+np.sum(b);energy=np.sum(x)+np.sum(y)
        if total<=0 or energy<=0:continue
        p=np.sum(b)/total;q=np.sum(y)/energy;L=(np.sum(a*a)+np.sum(b*b))/total**2
        result[i]=[p,q,L,float((p-.5)*(q-.5)<-1e-12)]
    return result


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED;prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end);profiles={}
    references=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    for name in TICKERS:
        file=raw_audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        t=raw_audit.read(file,FIELDS,end)
        norm=t.astype({k:'float64' for k in FIELDS[1:]}).copy();norm.timestamp=norm.timestamp.astype('datetime64[ns]')
        norm.insert(0,'ticker',name);norm=norm.sort_values('timestamp').reset_index(drop=True)
        sha=raw_audit.sha(norm);record=references.loc[(end,name)]
        assert len(norm)==record.rows and sha==record.sha256
        FLOW_SOURCES.append(dict(end=end,ticker=name,rows=len(norm),sha256=sha))
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        times=(dates.to_numpy()[:,None]+pd.to_timedelta(600+10*np.arange(51),unit='min').to_numpy()).ravel()
        grid=norm.set_index('timestamp').reindex(times)
        profile=half_flow(*(grid[c].to_numpy().reshape(-1,51) for c in ('open','close','volume')))
        if name=='IRAO':profile[dates==BAD]=np.nan
        profiles[name]=profile
    INTRA[id(raw)]=profiles;return raw


def add_profile(raw,q):
    out=np.full((len(q),4),np.nan)
    for name,ids in q.groupby('ticker').indices.items():
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']);pos=axis.searchsorted(q.date.iloc[ids],side='left')-1
        known=pos>=0;out[ids[known]]=INTRA[id(raw)][name][pos[known]]
    return q.assign(**dict(zip(FIELDS551,out.T)))


def attach(raw,q):return add_profile(raw,prior.attach(raw,q))
def pairs(raw):return add_profile(raw,prior.pairs(raw))


def costs(r):return np.asarray(r)[:,None]*np.expm1(-BSTEP)[None,:]+BSTEP[None,:]
def action(r):return prior.first_min(costs(np.maximum(0.,np.asarray(r))))


def ridge(values,y):
    parameters=np.array([standard(values[:,j]) for j in range(values.shape[1])])
    U=np.column_stack([standardize(values[:,j],parameters[j]) for j in range(values.shape[1])])
    center=U.mean(axis=0);Z=U-center;mean=y.mean()
    gram=np.array([[np.sum(Z[:,j]*Z[:,k]) for k in range(Z.shape[1])] for j in range(Z.shape[1])])
    rhs=np.array([np.sum(Z[:,j]*(y-mean)) for j in range(Z.shape[1])])
    beta=np.linalg.solve(gram+22*np.eye(Z.shape[1]),rhs)
    c=(22+y.sum())/(22+len(y))
    return parameters,center,beta,c


def ridge_value(values,model):
    parameters,center,beta,c=model
    U=np.column_stack([standardize(values[:,j],parameters[j]) for j in range(values.shape[1])])
    return c+((U-center)*beta).sum(axis=1)


def inputs(q,cal):
    F=q[['X0','X1','X2']].to_numpy()*cal
    F0=F[:,0];G=np.log(F.max(axis=1)/F.min(axis=1))
    W=np.column_stack([G,np.log(F0),q[['p551','q551','L551']].to_numpy()])
    return F0,G,W


def fit(p,cutoff):
    legacy=prior.earlier.legacy_fit(p,cutoff);tau=pd.Timestamp(cutoff)-pd.Timedelta(days=126)
    valid=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    valid&=np.isfinite(p[prior.FEATURES]).all(axis=1)
    z=p.loc[valid];nA=np.zeros((3,17),int);nS=nA.copy();cal=np.ones((3,17,3));models={}
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=z.iloc[ids]
        A=q.loc[q.tp.lt(tau)];S=q.loc[q.date.ge(tau)&np.isfinite(q[FIELDS551]).all(axis=1)]
        nA[hi,ni]=len(A);nS[hi,ni]=len(S)
        if len(A)>=22:cal[hi,ni]=(22+(A.rv.to_numpy()[:,None]/A[['X0','X1','X2']].to_numpy()).sum(axis=0))/(22+len(A))
        if min(len(A),len(S))<22:continue
        F0,G,W=inputs(S,cal[hi,ni]);median=np.array([np.median(F0),np.median(G)])
        high=G>median[1]+1e-12;opposing=S.O551.eq(1).to_numpy()
        groups=np.column_stack([high,opposing,high&opposing]);y=S.rv.to_numpy()/F0
        model=ridge(W,y);r0=ridge_value(W,model);residual=y-r0
        count=groups.sum(axis=0);alpha=np.zeros(3);extreme=np.zeros((3,2))
        for j in range(3):
            v=residual[groups[:,j]]
            if not len(v):continue
            alpha[j]=v.sum()/(22+len(v))
            extreme[j]=[(v.sum()-v.max())/(22+len(v)-1),(v.sum()-v.min())/(22+len(v)-1)]
        models[(h,name)]=(median,model,count,alpha,extreme)
    return legacy,nA,nS,cal,models


def stable_actions(base,alpha,extreme):
    initial=action(base+alpha)
    lower=action(base+extreme[0]);upper=action(base+extreme[1])
    unstable=(initial!=lower)|(initial!=upper)
    veto=unstable&(initial!=0)
    result=initial.copy();result[unstable]=0
    return result,veto


def decide(q,model):
    legacy,nA,nS,cal,models=model
    D=prior.earlier.controls(q,legacy)[1]
    V=np.repeat(D[:,None],3,axis=1);F0=D.copy();Vc=D.copy()
    available=np.zeros(len(q),bool);choices=np.zeros((len(q),3),int);control_choice=np.zeros(len(q),int)
    level=np.zeros(len(q),int);eligible=np.zeros((len(q),3),bool);veto=np.zeros_like(eligible)
    for (h,name),ids in q.groupby(['h','ticker']).indices.items():
        if (h,name) not in models:continue
        complete=np.isfinite(q[prior.FEATURES+FIELDS551].to_numpy()[ids]).all(axis=1)
        use=ids[complete]
        if not len(use):continue
        median,reg,count,alpha,extreme=models[(h,name)];qq=q.iloc[use]
        f,g,W=inputs(qq,cal[H.index(h),TICKERS.index(name)]);base=ridge_value(W,reg)
        high=g>median[1]+1e-12;opposing=qq.O551.eq(1).to_numpy()
        gates=np.column_stack([high,opposing,high&opposing])
        F0[use]=f;available[use]=True;level[use]=np.log(f/median[0])>1e-12
        ci=action(base);control_choice[use]=ci;Vc[use]=f*np.exp(BSTEP[ci])
        eligible[use]=gates
        for j in range(3):
            permitted=gates[:,j]&(count[j]>0)
            index=np.zeros(len(use),int)
            index[permitted]=action(base[permitted]+alpha[j])
            if j==2 and count[j]>0:
                corrected,blocked=stable_actions(base[permitted],alpha[j],extreme[j])
                index[permitted]=corrected;veto[use[permitted],j]=blocked
            choices[use,j]=index;V[use,j]=f*np.exp(BSTEP[index])
    return V,D,F0,Vc,available,choices,control_choice,level,eligible,veto


def predict(q,model):
    V,D,F0,Vc,available,*_=decide(q,model)
    return V,D,Vc,np.repeat(available[:,None],3,axis=1),np.log(V/Vc[:,None])


def timing(q,F0,available,choices,level):
    y=q.rv.to_numpy()/F0;C=costs(y);n=len(q);rows=[]
    keys=pd.DataFrame(dict(ticker=q.ticker.to_numpy(),quarter=q.date.dt.to_period('Q').to_numpy(),T=level))
    for j,k in enumerate(K):
        own=np.zeros(n);placebo=np.zeros(n);mixed=0
        own[available]=C[np.flatnonzero(available),choices[available,j]]
        table=keys.loc[available].assign(choice=choices[available,j])
        for _,ids in table.groupby(['ticker','quarter','T'],sort=False).indices.items():
            positions=table.index.to_numpy()[ids];indices=choices[positions,j]
            probability=np.bincount(indices,minlength=3)/len(indices)
            placebo[positions]=(C[positions]*probability).sum(axis=1)
            if np.unique(indices).size>=2:mixed+=len(indices)
        a=float(pd.Series(own).groupby(q.ticker.to_numpy()).mean().mean());b=float(pd.Series(placebo).groupby(q.ticker.to_numpy()).mean().mean())
        rows.append(dict(h=int(q.h.iloc[0]) if n else 0,k=k,n=n,own=a,placebo=b,advantage=b-a,mixed=mixed))
    return rows


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];time=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,D,F0,Vc,ok,choice,reference,T,eligible,veto=decide(q,model)
                rates=np.column_stack([q.B,D,F0,Vc,x]);values=loss(q.rv.to_numpy()[:,None],rates)
                base,common,fixed,control,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,control=common,v0=fixed,diagonal=control))
                if block==str(year):
                    for j,rule in zip((1,3,4,5,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    time.extend(dict(branch=branch,**record) for record in timing(q,F0,ok,choice,T))
                    for ni,name in enumerate(TICKERS):
                        own=q.ticker.eq(name).to_numpy();available=own&ok;hi=H.index(h)
                        for j,k in enumerate(K):diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n_a=int(model[1][hi,ni]),n_s=int(model[2][hi,ni]),available=int(available.sum()),eligible=int((own&eligible[:,j]).sum()),raised=int((available&(choice[:,j]==1)).sum()),lowered=int((available&(choice[:,j]==2)).sum()),veto=int((own&veto[:,j]).sum())))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('timing',time),('sources',CLOCK_SOURCES),('component_sources',COMPONENT_SOURCES),('flow_sources',FLOW_SOURCES),('INPUTS',INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_551/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_551/REZ.csv').is_file()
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
def forecasts(period,h,n=551):
    assert FINAL_APPROVED and n==551
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H551_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_551/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_551/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[551]=rules
    previous.metrics.audit(551,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[551]=rules;previous.core.binding.retained_baseline(551);previous.metrics.old.rmse_comparison(551)
    for rule in rules:previous.metrics.old.benchmark_tables(551,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_551/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_551.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_551.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_551.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_551.csv',index=False)
    pd.DataFrame(FLOW_SOURCES).to_csv(ROOT/'proverka/FLOW_SOURCES_551.csv',index=False)
    print('551 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
