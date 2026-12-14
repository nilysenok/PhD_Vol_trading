"""K556 independent phase aggregation and prospective regret."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug549 as prior
from krug549 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,standard,standardize,decomposition
from krug522 import audit as raw_audit
OUT=ROOT/'proverka/early_553'
EARLY_APPROVED=False
FINAL_APPROVED=False
GRID={}
EDGES={}
GRID_SOURCES=[]
COEFS=[]


def coarse(O,r):
    r=np.asarray(r,float);out=[]
    for phase in (0,1):
        value=float(O)
        if phase and len(r):value+=r[0]**2
        for k in range(phase,len(r),2):
            value+=(r[k]+r[k+1])**2 if k+1<len(r) else r[k]**2
        out.append(value)
    return np.array(out)


def grids(table):
    time=pd.DatetimeIndex(table.timestamp);cl=table.close.to_numpy(float)
    assert time.is_unique and time.is_monotonic_increasing and not time.hasnans
    assert np.isfinite(cl).all() and (cl>0).all()
    day=time.normalize();records=[]
    for date,ids in pd.Series(np.arange(len(time)),index=day).groupby(level=0):
        index=ids.to_numpy();r=np.log(cl[index[1:]]/cl[index[:-1]])
        has=index[0]>0
        if not has and not len(r):continue
        O=np.log(cl[index[0]]/cl[index[0]-1])**2 if has else 0.
        d=O+np.sum(r*r)
        good=has and len(r)>=3 and bool((np.diff(time.asi8[index])==pd.Timedelta(minutes=10).value).all()) and d>0
        values=np.full(5,np.nan)
        if good:
            Q=coarse(O,r);C=(O*O+np.sum(r**4))/d**2
            values=np.array([Q[0],Q[1],d,C,O])
        records.append(dict(date=date,rv=d,O=O,**dict(zip(['Q0','Q1','grid_d','grid_C','grid_O'],values))))
    return pd.DataFrame(records,columns=['date','rv','O','Q0','Q1','grid_d','grid_C','grid_O']).set_index('date')


def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03')),'Only authorized prefixes'
    prior.EARLY_APPROVED=True;prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end);profiles={};edges={}
    references=pd.read_csv(raw_audit.OUT/'inputs.csv').set_index(['end','ticker'])
    for name in TICKERS:
        path=raw_audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        table=raw_audit.read(path,['timestamp','open','close'],end);known=references.loc[(end,name)]
        sha=raw_audit.sha(table);assert len(table)==known.rows and sha==known.bar_sha256
        GRID_SOURCES.append(dict(end=end,ticker=name,rows=len(table),sha256=sha))
        measured=grids(table);anchor=raw_audit.bars(table)
        assert not raw_audit.mismatch(measured.rv,anchor.rv).any()
        assert not raw_audit.mismatch(measured.O,anchor['first']).any()
        own=raw.loc[raw.ticker.eq(name)];date=pd.DatetimeIndex(own.date)
        values=measured.reindex(date)[['Q0','Q1','grid_d','grid_C','grid_O']].to_numpy()
        if name=='IRAO':values[date==BAD]=np.nan
        profiles[name]=values
        y=own.rv.reset_index(drop=True).copy();bad=~np.isfinite(y)|(y<=0)
        if name=='IRAO':bad|=date==BAD
        y[bad]=np.nan
        edges[name]=np.column_stack([y.shift(22).to_numpy(),y.shift().rolling(21,min_periods=21).mean().to_numpy()])
    GRID[id(raw)]=profiles;EDGES[id(raw)]=edges;return raw


def add_grid(raw,q):
    out=np.full((len(q),7),np.nan)
    for name,ids in q.groupby('ticker').indices.items():
        dates=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']);pos=dates.searchsorted(q.date.iloc[ids],side='left')-1
        known=pos>=0
        out[ids[known],:5]=GRID[id(raw)][name][pos[known]]
        out[ids[known],5:]=EDGES[id(raw)][name][pos[known]]
    return q.assign(**dict(zip(['Q0','Q1','grid_d','grid_C','grid_O','phase_o','phase_m'],out.T)))


def pairs(raw):return add_grid(raw,prior.pairs(raw))
def attach(raw,q):return add_grid(raw,prior.attach(raw,q))


def evaluate(values,model):
    parameters,center,mean,beta=model
    T=np.column_stack([standardize(values[:,j],parameters[j]) for j in range(values.shape[1])])
    result=mean+((T-center)[:,:,None]*beta[None,:,:]).sum(axis=1)
    result[:,0]=0.
    return result


def alternative(q,Q):
    o=q.phase_o.to_numpy();m=q.phase_m.to_numpy();p=Q+o+2*m
    return np.column_stack([prior.clean_small((Q-o)/p),prior.clean_small((Q+o-2*m)/p)])


def phases(q,reg):
    estimated=evaluate(q[['u549','v549']].to_numpy(),reg)
    index=prior.first_min(estimated);ordered=np.sort(estimated,axis=1);margin=ordered[:,1]-ordered[:,0]
    grid=np.isfinite(q[['Q0','Q1','grid_d','grid_C','grid_O','phase_o','phase_m']]).all(axis=1).to_numpy()&(q.grid_d.to_numpy()>0)
    unstable=np.zeros(len(q),bool);average=index.copy();middle=index.copy()
    if grid.any():
        good=q.iloc[np.flatnonzero(grid)];q0=good.Q0.to_numpy();q1=good.Q1.to_numpy()
        d0=evaluate(alternative(good,q0),reg);d1=evaluate(alternative(good,q1),reg);dm=evaluate(alternative(good,(q0+q1)/2),reg)
        unstable[grid]=prior.first_min(d0)!=prior.first_min(d1)
        average[grid]=prior.first_min((d0+d1)/2);middle[grid]=prior.first_min(dm)
    return index,margin,grid,unstable,average,middle


def regret_features(q,margin,unstable):
    return np.column_stack([margin,abs(q.Q0.to_numpy()-q.Q1.to_numpy())/q.grid_d.to_numpy(),q.grid_C.to_numpy(),unstable.astype(float)])


def ridge(values,y):
    parameters=np.array([standard(values[:,j]) for j in range(values.shape[1])])
    T=np.column_stack([standardize(values[:,j],parameters[j]) for j in range(values.shape[1])]);center=T.mean(axis=0);Z=T-center
    gram=np.array([[np.sum(Z[:,j]*Z[:,k]) for k in range(Z.shape[1])] for j in range(Z.shape[1])]);mean=y.mean()
    rhs=np.array([np.sum(Z[:,j]*(y-mean)) for j in range(Z.shape[1])]);beta=np.linalg.solve(gram+22*np.eye(Z.shape[1]),rhs)
    return parameters,center,mean,beta


def ridge_value(values,model):
    parameters,center,mean,beta=model
    T=np.column_stack([standardize(values[:,j],parameters[j]) for j in range(values.shape[1])])
    return mean+((T-center)*beta).sum(axis=1)


def margin_threshold(margin,grid,unstable):
    n=int(unstable.sum())
    return float(np.sort(margin[grid])[n-1]) if n else None


def fit(p,cutoff):
    legacy=prior.earlier.legacy_fit(p,cutoff);tau=pd.Timestamp(cutoff)-pd.Timedelta(days=126);eta=pd.Timestamp(cutoff)-pd.Timedelta(days=63)
    good=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    good&=np.isfinite(p[prior.FEATURES]).all(axis=1)
    z=p.loc[good];nA=np.zeros((3,17),int);nS=nA.copy();npre=nA.copy();npost=nA.copy();cal=np.ones((3,17,3));models={}
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=z.iloc[ids];A=q.loc[q.tp.lt(tau)];S=q.loc[q.date.ge(tau)]
        nA[hi,ni]=len(A);nS[hi,ni]=len(S)
        if min(len(A),len(S))<22:continue
        c=(22+(A.rv.to_numpy()[:,None]/A[['X0','X1','X2']].to_numpy()).sum(axis=0))/(22+len(A));cal[hi,ni]=c
        F=S[['X0','X1','X2']].to_numpy()*c;R=prior.relative(S.rv.to_numpy(),F)
        J=int(prior.first_min(R.mean(axis=0)));U=prior.regression(S[['u549','v549']].to_numpy(),R)
        iu,M,grid,unstable,average,middle=phases(S,U);count=int(unstable.sum())
        threshold=margin_threshold(M,grid,unstable)
        first=S.tp.lt(eta).to_numpy();last=S.date.ge(eta).to_numpy()&grid
        npre[hi,ni]=int(first.sum());npost[hi,ni]=int(last.sum());post=None;pre_info=None
        if min(first.sum(),last.sum())>=22:
            sub=S.iloc[np.flatnonzero(first)];subR=R[first];Jprime=int(prior.first_min(subR.mean(axis=0)));Uprime=prior.regression(sub[['u549','v549']].to_numpy(),subR)
            postq=S.iloc[np.flatnonzero(last)];index,margin,_,fragile,_,_=phases(postq,Uprime)
            realized=R[last];e=realized[np.arange(len(postq)),index]-realized[:,Jprime]
            values=regret_features(postq,margin,fragile)
            post=(ridge(values,e),ridge(values[:,:3],e));pre_info=(Jprime,Uprime)
        models[(h,name)]=(J,U,threshold,post,pre_info)
    return legacy,nA,nS,cal,models,npre,npost


def decide(q,model):
    legacy,nA,nS,cal,models,npre,npost=model
    D=prior.earlier.controls(q,legacy)[1];V=np.repeat(D[:,None],3,axis=1);other=V.copy();Jforecast=D.copy();Uforecast=D.copy();F=np.repeat(D[:,None],3,axis=1)
    available=np.zeros(len(q),bool);gridall=available.copy();unstableall=available.copy();activeall=available.copy()
    choices=np.zeros((len(q),3),int);controls=choices.copy();Uindex=np.zeros(len(q),int);Jindex=Uindex.copy()
    for (h,name),ids in q.groupby(['h','ticker']).indices.items():
        if (h,name) not in models:continue
        use=ids[np.isfinite(q[prior.FEATURES].to_numpy()[ids]).all(axis=1)]
        if not len(use):continue
        J,U,threshold,post,_=models[(h,name)];qq=q.iloc[use]
        f=qq[['X0','X1','X2']].to_numpy()*cal[H.index(h),TICKERS.index(name)];F[use]=f
        iu,M,grid,fragile,average,middle=phases(qq,U)
        result=np.repeat(iu[:,None],3,axis=1);control=result.copy()
        result[grid&fragile,0]=J
        if threshold is not None:control[grid&(M<=threshold),0]=J
        result[grid,1]=average[grid];control[grid,1]=middle[grid]
        if post is not None and grid.any():
            values=regret_features(qq.iloc[np.flatnonzero(grid)],M[grid],fragile[grid])
            result[grid,2]=np.where(ridge_value(values,post[0])>1e-12,J,iu[grid])
            control[grid,2]=np.where(ridge_value(values[:,:3],post[1])>1e-12,J,iu[grid]);activeall[use[grid]]=True
        V[use]=np.take_along_axis(f,result,axis=1);other[use]=np.take_along_axis(f,control,axis=1)
        Uforecast[use]=f[np.arange(len(use)),iu];Jforecast[use]=f[:,J]
        available[use]=True;gridall[use]=grid;unstableall[use]=fragile;choices[use]=result;controls[use]=control;Uindex[use]=iu;Jindex[use]=J
    return V,D,Jforecast,Uforecast,other,available,gridall,unstableall,activeall,choices,controls,Uindex,Jindex,F


def phase_table(q,decision):
    V,D,J,U,other,available,grid,unstable,active,choices,controls,iu,ij,F=decision
    R=prior.relative(q.rv.to_numpy(),F);difference=R[np.arange(len(q)),iu]-R[np.arange(len(q)),ij]
    aggregate=lambda a:float(pd.Series(a).groupby(q.ticker.to_numpy()).mean().mean())
    return dict(n=len(q),grid=int(grid.sum()),unstable=int(unstable.sum()),active=int(active.sum()),
        regret=aggregate(np.where(grid&unstable,difference,0.)),stable_regret=aggregate(np.where(grid&~unstable,difference,0.)))


def early():
    assert EARLY_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];phase=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start);z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)];decision=decide(q,model)
                x,D,J,U,other,ok,grid,fragile,active,choice,reference,iu,ij,F=decision
                rates=np.column_stack([q.B,D,J,U,x,other]);scores=loss(q.rv.to_numpy()[:,None],rates)
                base,common,fixed,control,*values=pd.DataFrame(scores).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=values[j],delta=values[j]-base,control=common,v0=fixed,diagonal=control,unbounded=values[j+3]))
                if block==str(year):
                    for j,rule in zip((1,3,4,5,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    detail=phase_table(q,decision);phase.append(dict(branch=branch,h=h,**detail))
                    np.testing.assert_allclose(values[0]-control,-detail['regret'],rtol=1e-12,atol=1e-14)
                    for ni,name in enumerate(TICKERS):
                        own=q.ticker.eq(name).to_numpy();hi=H.index(h)
                        for j,k in enumerate(K):diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n_a=int(model[1][hi,ni]),n_s=int(model[2][hi,ni]),available=int((own&ok).sum()),grid=int((own&grid).sum()),unstable=int((own&fragile).sum()),changed=int((own&ok&(choice[:,j]!=iu)).sum()),other=int((own&ok&(choice[:,j]!=reference[:,j])).sum()),n_pre=int(model[5][hi,ni]),n_post=int(model[6][hi,ni])))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('phase',phase),('sources',prior.CLOCK_SOURCES),('component_sources',prior.COMPONENT_SOURCES),('grid_sources',GRID_SOURCES),('INPUTS',prior.INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)


def predict(q,model):
    V,D,J,U,other,available,*rest=decide(q,model)
    ok=np.repeat(q.B.notna().to_numpy()[:,None],3,axis=1)
    return V,D,U,ok,np.log(V/U[:,None])


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_553/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_553/REZ.csv').is_file()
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
def forecasts(period,h,n=553):
    assert FINAL_APPROVED and n==553
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H553_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_553/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_553/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[553]=rules
    previous.metrics.audit(553,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[553]=rules;previous.core.binding.retained_baseline(553);previous.metrics.old.rmse_comparison(553)
    for rule in rules:previous.metrics.old.benchmark_tables(553,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_553/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_553.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_553.csv',index=False)
    pd.DataFrame(GRID_SOURCES).to_csv(ROOT/'proverka/GRID_SOURCES_553.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_553.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_553.csv',index=False)
    print('553 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
