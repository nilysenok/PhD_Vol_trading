"""Independent K566. The only imported forecasting harness is the pre-existing independent audit."""
import argparse
from math import fsum
import numpy as np
import pandas as pd
import krug560 as old
from krug560 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_563'
M=('donors563','marketY','marketR','volR','netJ','netF')
COLS=old.W+M
STATES={};COEF=[];SOURCES=old.SOURCES

def peers(source):
    table={}
    for t,b in source.sort_values(['ticker','date']).groupby('ticker'):
        yy=b.set_index('date').rv.astype(float).copy()
        if t=='IRAO':yy.loc[yy.index==BAD]=np.nan
        y=yy.to_numpy();B=np.full(len(y),np.nan)
        if len(y)>22:
            w=np.lib.stride_tricks.sliding_window_view(y[:-1],22)
            ok=(w>0).all(1)&np.isfinite(w).all(1)
            B[22:][ok]=w[ok].mean(1)
        good=(y>0)&(B>0)&np.isfinite(y)
        j=b.jump.to_numpy()[good];R=np.log(y[good]/B[good])
        table[t]=pd.DataFrame(np.column_stack([np.log(y[good]),R,j>0,j/y[good]]),index=yy.index[good])
    out={}
    for t,b in source.groupby('ticker'):
        idx=pd.DatetimeIndex(b.date)
        a=np.stack([table[other].reindex(idx).to_numpy() for other in sorted(table) if t!=other])
        m=np.isfinite(a[:,:,0]).sum(0)
        mu=np.nansum(a,axis=0)/np.maximum(m,1)[:,None]
        sd=np.sqrt(np.nansum((a[:,:,1]-mu[:,1])**2,axis=0)/np.maximum(m,1))
        v=np.column_stack([m/16,mu[:,0],mu[:,1],sd,mu[:,2],mu[:,3]])
        v[m<2,1:]=0.
        out[t]=pd.DataFrame(v,index=idx,columns=M)
    return out

def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    _,s=old.prev.last.STATES[id(raw)]
    STATES[id(raw)]=peers(s)
    return raw

def enrich(raw,p):
    score=np.full((len(p),6),np.nan)
    for t,i in p.groupby('ticker').indices.items():
        tab=STATES[id(raw)][t]
        assert tab.index.is_monotonic_increasing and tab.index.is_unique
        dates=pd.DatetimeIndex(p.date.iloc[i])
        pos=tab.index.searchsorted(dates,side='left')-1
        use=pos>=0
        assert (tab.index[pos[use]]<dates[use]).all()
        score[i[use]]=tab.to_numpy()[pos[use]]
    return pd.concat([p,pd.DataFrame(score,columns=M,index=p.index)],axis=1)

def pairs(raw):return enrich(raw,old.pairs(raw))
def attach(raw,q):return enrich(raw,old.attach(raw,q))

def classify(p,cut):
    use=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[use].sort_values(['h','ticker','date']).copy()
    assert not z.duplicated(['h','ticker','tp']).any()
    z['tail563']=z.target_jump/z.B>1
    grouped=z.groupby(['h','tp']).tail563
    other=grouped.transform('sum')-z.tail563.astype(int)
    z['common563']=other>0
    z['personal563']=(other==0)&grouped.transform('size').eq(17)
    return z

def ridge(X,y,w=None):
    if w is None:
        w=np.ones(len(X));v=y-y.mean()
    else:
        if w.sum()==0:return np.zeros(X.shape[1]),0.
        X=X-np.average(X,axis=0,weights=w)
        v=y-np.average(y,weights=w)
    lhs=np.einsum('ij,i,ik->jk',X,w,X)+22*np.eye(X.shape[1])
    rhs=np.einsum('ij,i,i->j',X,w,v)
    sol=np.linalg.solve(lhs,rhs)
    err=np.max(abs(np.einsum('ij,j->i',lhs,sol)-rhs))
    assert np.isfinite(sol).all() and err<=1e-9*max(1.,np.max(abs(rhs)))
    return sol,err

def projection(X):
    # Decreasing isotonic regression: min over starts, max over ends of interval means.
    p,a,q=X.T
    left=(p+a)/2;right=(a+q)/2;total=(p+a+q)/3
    x=np.maximum.reduce([p,left,total]);z=np.minimum.reduce([q,right,total])
    y=np.minimum(np.maximum(left,total),np.maximum(a,right))
    return np.clip(np.column_stack([x,y,z]),0,1)

def train(v):
    n=len(v)
    y=v.rv.to_numpy();B=v.B.to_numpy();R=y/B;D=v.target_jump.to_numpy()/B;C=R-D
    assert (C>=0).all()
    share=fsum(C)/fsum(R) if R.sum()>0 else .5
    c=(fsum(C)+22*share)/(n+22);d=(fsum(D)+22*(1-share))/(n+22)
    A=np.minimum(1,D);T=np.maximum(0,D-1);Q=(D>1).astype(float);I=(D>0).astype(float)
    tm=T*v.common563.to_numpy();ti=T*v.personal563.to_numpy()
    tu=T-tm-ti
    count=lambda arr:int(np.sum(arr>0))
    assert count(tm)+count(ti)+count(tu)==count(Q)
    b=fsum(T)/count(Q) if Q.any() else 0.
    meta=dict(n=n,c=c,d=d,tail=count(Q),common=count(tm),personal=count(ti),unknown=count(tu),n_eff=fsum(R)**2/fsum(R*R) if R.sum()>0 else 0.)
    job=dict(meta=meta,b=b,co={})
    if n<22 or c==0:return job
    data=v[list(COLS)].to_numpy()
    assert np.isfinite(data).all()
    Z,param=old.prev.design(data)
    W,M=Z[:,:6],Z[:,6:]
    job.update(param=param,means=np.array([I.mean(),A.mean(),Q.mean()]))
    F=np.divide(D,R,out=np.zeros(n),where=R>0)
    co=job['co']
    for name,y in dict(I=I,A=A,Q=Q,C=C,D=D,T=T,R=R,known=tm+ti).items():co[name]=ridge(Z,y)
    for name,X,t in [('market',M,tm),('personal',W,ti),('market_swap',W,tm),('personal_swap',M,ti)]:
        co[name]=ridge(X,t)
    co['P22']=ridge(Z,F,R);co['V22']=ridge(Z,F)
    for x,y,z in [('C','D','R'),('A','T','D')]:
        u,v,w=[co[j][0] for j in (x,y,z)]
        assert np.max(abs(u+v-w))<=1e-9*max(1,np.max(abs(u)),np.max(abs(v)),np.max(abs(w)))
    return job

def fit(p,cut):
    base=old.prev.earlier.legacy_fit(p,cut)
    z=classify(p,cut);jobs={}
    for (h,t),v in z.groupby(['h','ticker']):
        job=jobs[h,t]=train(v)
        for name,(vec,error) in job['co'].items():
            meta=job['meta']
            row=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,n=meta['n'],c=meta['c'],d=meta['d'],b=job['b'],model=name,active=True,residual=error)
            row.update({f'b{i}':x for i,x in enumerate(vec)})
            COEF.append(row)
    return base,jobs

def predict(q,model):
    legacy,jobs=model;D0=old.prev.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);V=P.copy();T0=D0.copy();I0=D0.copy();U=D0.copy();K0=D0.copy()
    ok=np.zeros(len(q),bool);share=np.full((len(q),2),np.nan);bad=np.zeros(len(q),bool)
    for key,ix in q.groupby(['h','ticker']).indices.items():
        job=jobs.get(key)
        if job is None or job['meta']['n']<22:continue
        c,d=job['meta']['c'],job['meta']['d'];ell=c+d
        i=ix[q.B.to_numpy()[ix]>0]
        if not len(i):continue
        B=q.B.to_numpy()[i];I0[i]=B*ell
        if not job['co']:
            P[i]=V[i]=I0[i,None];T0[i]=U[i]=K0[i]=I0[i];continue
        x=q[list(COLS)].to_numpy()[i]
        assert np.isfinite(x).all()
        Z=old.prev.design(x,job['param'])[0];ok[i]=True
        def L(name,a=Z):return np.einsum('ij,j->i',a,job['co'][name][0])
        def pos(delta):return B*ell*np.exp(2*np.arcsinh(delta/(2*ell)))
        T0[i]=pos(L('D'));U[i]=pos(L('R'));K0[i]=pos(L('A')+L('known'))
        mu=job['means'];m=mu+np.column_stack([L('I'),L('A'),L('Q')])
        bad[i]=(m[:,0]<m[:,1])|(m[:,1]<m[:,2])
        for j,(dest,vals,name) in enumerate([(P,projection(m),'P22'),(V,np.clip(m,0,1),'V22')]):
            dest[i,0]=pos(vals[:,1]-mu[1]+job['b']*(vals[:,2]-mu[2]))
            g=np.clip(d/ell+L(name),0,1);share[i,j]=g
            dest[i,1]=B*(2*c)/((1-g)+c/ell)
        P[i,2]=pos(L('A')+L('market',Z[:,6:])+L('personal',Z[:,:6]))
        V[i,2]=pos(L('A')+L('market_swap',Z[:,:6])+L('personal_swap',Z[:,6:]))
    return P,D0,I0,T0,V,U,K0,ok,bad,share

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);rows=[];parts=[];diagnostics=[];extra=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        cuts=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in cuts:
            model=fit(p,start);query=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=query[query.h.eq(h)];good=allq.rv.gt(0).to_numpy();q=allq[good]
                X,D0,I0,T,V,U,K0,ok,bad,share=predict(allq,model)
                rates=np.column_stack([allq.B,D0,I0,X,T,V,U,K0])[good]
                scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6],unbounded=scores[7+j]))
                for k,idx in [(5,10),(63,11)]:extra.append(dict(branch=branch,block=block,h=h,k=k,loss=scores[idx]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    for t in TICKERS:
                        active=ok&allq.ticker.eq(t).to_numpy()
                        rec=dict(branch=branch,h=h,ticker=t,**model[1][h,t]['meta'],available=int(active.sum()),violations=int(bad[active].sum()))
                        for j,k in enumerate(K):rec[f'changed{k}']=int((abs(np.log(X[active,j]/V[active,j]))>1e-12).sum())
                        use=active&good;sub=allq[use]
                        R=(sub.rv/sub.B).to_numpy();F=(sub.target_jump/sub.rv).to_numpy()
                        rec['score_p'],rec['score_v']=np.sum(R[:,None]*(share[use]-F[:,None])**2,axis=0)
                        diagnostics.append(rec)
            print('EARLY563',branch,block,flush=True)
    pd.DataFrame([dict(branch=r['branch'],block=r['block'],h=r['h'],k=r['k'],loss=r['unbounded']) for r in rows]).to_csv(OUT/'unbounded.csv',index=False)
    for name,value in [('validation',rows),('decomposition',parts),('diagnostics',diagnostics),('coef',COEF),('sources',SOURCES),('extra',extra)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)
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
def forecasts(period,h,n=563):
    assert FINAL_APPROVED and n==563
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H563_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready563']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_563.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H563_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_563.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H563_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready563.to_numpy()
                wait(DATA/f'krug_563/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_563/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent563',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_563.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_563.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_563.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_563/CHANNELS.csv')
    previous.metrics.old.RULES[563]=rules
    previous.metrics.audit(563,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[563]=rules;previous.core.binding.retained_baseline(563);previous.metrics.old.rmse_comparison(563)
    for rule in rules:previous.metrics.old.benchmark_tables(563,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_563/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_563.csv',index=False)
    print('PASS independent563 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
