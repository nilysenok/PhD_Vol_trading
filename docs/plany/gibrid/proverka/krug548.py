"""K551 independent ordinary-day and size-phase covariance verification.
No executor imports; permitted independent 545/546 components only.
"""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug545 as old
from krug545 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,standard,standardize,response
OUT=ROOT/'proverka/early_548'
EARLY_APPROVED=False
FINAL_APPROVED=False
PHASE={}
NAMES=['newM','newa','newc']
NUMERICAL=[]
BASE='H152_P22'


def phase_series(raw):
    out={}
    for name,ids in raw.groupby('ticker').indices.items():
        q=raw.iloc[ids]
        v=q[['O','rv']].reset_index(drop=True).copy()
        bad=~np.isfinite(v).all(axis=1)|(v.rv<=0)
        if name=='IRAO':bad|=q.date.reset_index(drop=True).eq(BAD)
        v.loc[bad,:]=np.nan
        ratio=v.O/v.rv
        short=v.rolling(5,min_periods=5).sum()
        long=v.shift(5).rolling(17,min_periods=17).sum()
        A=short.O/short.rv-long.O/long.rv
        E=ratio.rolling(5,min_periods=5).mean()-ratio.shift(5).rolling(17,min_periods=17).mean()
        out[name]=np.column_stack([A.to_numpy(),E.to_numpy()])
    return out


def phase_queries(raw,query,profiles=None):
    if profiles is None:profiles=PHASE[id(raw)]
    dates=pd.DatetimeIndex(query.date.unique()).sort_values()
    A=np.full((len(dates),17),np.nan);E=A.copy()
    for j,name in enumerate(TICKERS):
        axis=pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date'])
        pos=axis.searchsorted(dates,side='left')-1
        ready=pos>=0
        A[ready,j]=profiles[name][pos[ready],0];E[ready,j]=profiles[name][pos[ready],1]
    M=np.full_like(A,np.nan);N=M.copy()
    for j in range(17):
        M[:,j]=np.delete(A,j,axis=1).mean(axis=1)
        N[:,j]=np.delete(E,j,axis=1).mean(axis=1)
    t=dates.get_indexer(query.date);i=pd.Index(TICKERS).get_indexer(query.ticker)
    ownA=A[t,i];ownE=E[t,i];market=M[t,i];normal=N[t,i]
    a=ownE-normal;c=(ownA-ownE)-(market-normal)
    valid=np.isfinite(np.column_stack([ownA,ownE,market,normal])).all(axis=1)
    np.testing.assert_allclose((a+c)[valid],(ownA-market)[valid],rtol=1e-12,atol=1e-14)
    return query.assign(newM=market,newa=a,newc=c)


def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end);PHASE[id(raw)]=phase_series(raw)
    return raw


def attach(raw,query):return phase_queries(raw,old.attach(raw,query))
def pairs(raw):return phase_queries(raw,old.pairs(raw))


def legacy_fit(p,cutoff):
    base=old.prior.prior.fit(p,cutoff)
    good=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[good]
    C=old.prior.prior.predict(z,base)[0][:,1]
    width=np.zeros((3,17,7))
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        width[H.index(h),TICKERS.index(name)]=old.estimate(z[['fast','P22']].to_numpy()[ids],z.breadth.to_numpy()[ids],z.rv.to_numpy()[ids]/C[ids])
    return base,width


def controls(q,model):
    base,width=model
    C=old.prior.prior.predict(q,base)[0][:,1]
    shift,_=old.apply(q,width,['fast','P22'],'breadth')
    return C,C*np.exp(shift)


def scalar(v,r):
    return response(v,r,np.ones(len(r)),len(r)>=22 and bool(np.any(v)))


def fit(p,cutoff):
    legacy=legacy_fit(p,cutoff)
    good=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    good &= np.isfinite(p[NAMES]).all(axis=1)
    z=p.loc[good];D=controls(z,legacy)[1]
    counts=np.zeros((3,17),int);params=np.zeros((3,17,3,2));delta=np.zeros((3,17));gamma=np.zeros((3,17,3))
    projections=[np.zeros((3,17,2*dim+4)) for dim in (1,2,3)]
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=z.iloc[ids];n=len(q);counts[hi,ni]=n
        if n<22:continue
        values=q[NAMES].to_numpy();parameters=np.array([standard(values[:,j]) for j in range(3)])
        params[hi,ni]=parameters
        m,e,l=[standardize(values[:,j],parameters[j]) for j in range(3)]
        yy=q.rv.to_numpy();rr=yy/D[ids]
        delta[hi,ni]=scalar(m,rr);U=D[ids]*np.exp(delta[hi,ni]*m)
        for j,(W,s) in enumerate(((m[:,None],e),(np.column_stack([m,e]),l),(np.column_stack([m,e,l]),m*e))):
            info=old.projection(W,s);projections[j][hi,ni]=info
            x,_=old.project(W,s,np.repeat(info[None,:],n,axis=0))
            gamma[hi,ni,j]=scalar(x,yy/U)
    return legacy,counts,params,delta,projections,gamma


def predict(q,model):
    legacy,counts,params,delta,projections,gamma=model
    C,D=controls(q,legacy);idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    valid=np.isfinite(q[NAMES]).all(axis=1).to_numpy();ready=valid&(counts[idx]>=22)
    values=q[NAMES].to_numpy();pa=params[idx];normal=np.zeros_like(values)
    for j in range(3):
        use=ready&(pa[:,j,1]>0)
        normal[use,j]=np.tanh((values[use,j]-pa[use,j,0])/pa[use,j,1])
    m,e,l=normal.T;U=D*np.exp(np.where(ready,delta[idx]*m,0.))
    X=np.zeros((len(q),3))
    for j,(W,s) in enumerate(((m[:,None],e),(np.column_stack([m,e]),l),(np.column_stack([m,e,l]),m*e))):
        x,_=old.project(W,s,projections[j][idx]);X[:,j]=x
    shift=gamma[idx]*X;shift[~ready]=0.
    V=U[:,None]*np.exp(shift)
    # Available means complete observed query, even under a cold fit.
    return V,C,U,np.repeat(valid[:,None],3,axis=1),np.log(V/U[:,None])


def control_D(q,model):return controls(q,model[0])[1]


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)];x,c,i,ok,change=predict(q,model)
                rates=np.column_stack([q.B,c,i,x]);values=loss(q.rv.to_numpy()[:,None],rates)
                base,common,personal,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,control=common,v0=float(pd.DataFrame(loss(q.rv.to_numpy()[:,None],np.column_stack([q.B,c,control_D(q,model),x]))).groupby(q.ticker.to_numpy()).mean().mean().iloc[2]),diagonal=personal))
                if block==str(year):
                    for j,rule in enumerate(['C','I','P5','P22','P63']):
                        out=decomposition(q,rates[:,j+1]);parts.append(dict(branch=branch,h=h,rule=rule,**out))
                    for ni,name in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            use=q.ticker.eq(name).to_numpy();hi=H.index(h)
                            diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n=int(model[1][hi,ni]),delta=model[3][hi,ni],gamma=model[5][hi,ni,j],available=int(ok[use,j].sum()),changed=int((abs(change[use,j])>1e-12).sum())))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('sources',CLOCK_SOURCES),('component_sources',COMPONENT_SOURCES),('INPUTS',INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_548/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_548/REZ.csv').is_file()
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
def forecasts(period,h,n=548):
    assert FINAL_APPROVED and n==548
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H548_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_548/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_548/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[548]=rules
    previous.metrics.audit(548,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[548]=rules;previous.core.binding.retained_baseline(548);previous.metrics.old.rmse_comparison(548)
    for rule in rules:previous.metrics.old.benchmark_tables(548,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_548/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_548.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_548.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_548.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_548.csv',index=False)
    print('548 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
