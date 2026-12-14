from functools import lru_cache
"""K555 independent ray, conditional mean and QR verification; guarded early/final stages."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import krug549 as old
ROOT=old.ROOT;OUT=ROOT/'proverka/early_552'
H=old.H;K=old.K;TICKERS=old.TICKERS
FIT_AUDIT=[];COEFFICIENTS=[]
CHECK_EXECUTOR=False
FINAL_APPROVED=False


def geometry(F):
    g=np.log(F[:,1:]/F[:,[0]])
    a=F[:,[0]]/F[:,1:]-1
    return g,a


def extended(q,F):
    g,a=geometry(F)
    return np.column_stack([q[['u549','v549']].to_numpy(),np.log(F[:,0]),g,a])


def design(values,reg):
    parameters,center,mean,beta=reg
    T=np.column_stack([old.standardize(values[:,j],parameters[j]) for j in range(values.shape[1])])
    return np.column_stack([np.ones(len(values)),T-center])


def project_ray(d,g,a):
    size=np.max(abs(a),axis=1);b=np.zeros_like(a);use=size>0
    b[use]=a[use]/size[use,None]
    result=np.zeros_like(d)
    along=np.maximum(0.,np.sum(b[use]*(d[use]-g[use]),axis=1)/np.sum(b[use]**2,axis=1))
    result[use]=g[use]+b[use]*along[:,None]
    return result


def objective(X,y,b):
    eta=X@b;ratio=y*np.exp(-eta)
    value=np.sum(y*np.expm1(-eta)+eta)+11*np.dot(b,b)
    gradient=X.T@(1-ratio)+22*b
    return value,gradient


def projected(X,y,b):
    g=objective(X,y,b)[1]
    return float(np.max(abs(b-np.clip(b-g,-1,1))))


def optimize(X,y):
    p=X.shape[1]
    ans=minimize(lambda b:objective(X,y,b),np.zeros(p),jac=True,method='L-BFGS-B',bounds=[(-1.,1.)]*p,options={'gtol':1e-12,'ftol':0.,'maxiter':3000,'maxls':100})
    b=ans.x.copy()
    for cycle in range(2000):
        pg=projected(X,y,b)
        if pg<=2e-11:return b,pg
        # Coordinate Newton roots provide a second, independent polishing step.
        for j in range(p):
            x=X[:,j];rest=X@b-x*b[j]
            def gh(t):
                ratio=y*np.exp(-rest-t*x)
                return np.sum(x*(1-ratio))+22*t,np.sum(x*x*ratio)+22
            lo,hi=-1.,1.
            if gh(lo)[0]>=0:b[j]=lo;continue
            if gh(hi)[0]<=0:b[j]=hi;continue
            value=b[j]
            for _ in range(80):
                g,h=gh(value)
                if abs(g)<=2e-13:break
                if g>0:hi=value
                else:lo=value
                candidate=value-g/h
                if not lo<candidate<hi:candidate=(lo+hi)/2
                if candidate==value:break
                value=candidate
            b[j]=value
    pg=projected(X,y,b)
    assert pg<=1e-9,('KKT',pg)
    return b,pg


def weighted(X,y,w):
    p=X.shape[1];A=np.vstack([np.sqrt(w)[:,None]*X,np.sqrt(22.)*np.eye(p)])
    rhs=np.r_[np.sqrt(w)*(y-1),np.zeros(p)]
    Q,R=np.linalg.qr(A,mode='reduced');b=np.linalg.solve(R,np.sum(Q*rhs[:,None],axis=0))
    assert np.isfinite(A).all() and np.isfinite(b).all() and np.isfinite(rhs).all()
    residual=np.sum(A*b,axis=1)-rhs;gradient=np.sum(A*residual[:,None],axis=0)
    relative=np.linalg.norm(gradient,np.inf)/max(1.,np.linalg.norm(A,2)*np.linalg.norm(residual))
    assert relative<=1e-10,('QR backward residual',relative)
    return b,relative


def fit(p,cut):
    cut=pd.Timestamp(cut);tau=cut-pd.Timedelta(days=126)
    legacy=old.earlier.legacy_fit(p,cut)
    good=p.tp.lt(cut)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(old.BAD))
    good &= np.isfinite(p[old.FEATURES]).all(axis=1)
    z=p.loc[good];nA=np.zeros((3,17),int);nS=nA.copy();cal=np.ones((3,17,3));models={}
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=z.iloc[ids]
        A=q.loc[q.tp.lt(tau)];S=q.loc[q.date.ge(tau)]
        nA[hi,ni]=len(A);nS[hi,ni]=len(S)
        if min(len(A),len(S))<22:
            COEFFICIENTS.append(dict(cut=str(cut.date()),h=h,ticker=name,n_a=len(A),n_s=len(S),**{f'b{j}':np.nan for j in range(8)},pg=np.nan))
            continue
        c=(22+(A.rv.to_numpy()[:,None]/A[['X0','X1','X2']].to_numpy()).sum(axis=0))/(22+len(A));cal[hi,ni]=c
        F=S[['X0','X1','X2']].to_numpy()*c;Y=S.rv.to_numpy();R=old.relative(Y,F)
        U=old.regression(S[['u549','v549']].to_numpy(),R)
        W=extended(S,F);E=old.regression(W,R);X=design(W,E);y=Y/F[:,0]
        bq,pg=optimize(X,y);g,a=geometry(F);weights=np.sum(a*a,axis=1)
        bw,qr=weighted(X,y,weights);be,qre=weighted(X,y,np.ones(len(y)))
        total=weights.sum();normal=weights/weights.mean() if total>0 else np.zeros(len(y))
        bn,qrn=weighted(X,y,normal);share=float(weights.max()/total) if total>0 else 0.
        models[(h,name)]=(int(old.first_min(R.mean(axis=0))),U,E,bq,bw,be,bn,share)
        COEFFICIENTS.append(dict(cut=str(cut.date()),h=h,ticker=name,n_a=len(A),n_s=len(S),**{f'b{j}':bq[j] for j in range(8)},pg=pg))
        FIT_AUDIT.append(dict(cut=str(cut.date()),h=h,ticker=name,n_a=len(A),n_s=len(S),pg=pg,qr=qr,qr_equal=qre,qr_normal=qrn))
        # If executor coefficients are present, certify its solution on our own X,y.
        path=ROOT/('deep_552' if FINAL_APPROVED else 'early_552')/'COEF.csv'
        if CHECK_EXECUTOR and path.is_file():
            stored=pd.read_csv(path,dtype={'cut':str},float_precision='round_trip')
            row=stored[stored.cut.eq(str(cut.date()))&stored.h.eq(h)&stored.ticker.eq(name)]
            assert len(row)==1
            bb=row[[f'b{j}' for j in range(8)]].iloc[0].to_numpy()
            assert np.isfinite(bb).all() and (abs(bb)<=1).all()
            own_pg=projected(X,y,bb);assert own_pg<=1e-9,('executor KKT',cut,h,name,own_pg)
            FIT_AUDIT[-1]['stored_pg_independent']=own_pg
            FIT_AUDIT[-1]['max_beta_difference']=float(abs(bq-bb).max())
    return legacy,nA,nS,cal,models


def decide(q,model):
    legacy,nA,nS,cal,models=model
    D=old.earlier.controls(q,legacy)[1]
    V=np.repeat(D[:,None],3,axis=1);constant=D.copy();expanded_control=D.copy();unbounded=V.copy();normalized=D.copy()
    available=np.zeros(len(q),bool);choices=np.zeros((len(q),3),int);Echoice=np.zeros(len(q),int);share=np.zeros(len(q))
    errors=np.zeros((len(q),4))
    for (h,name),ids in q.groupby(['h','ticker']).indices.items():
        if (h,name) not in models:continue
        use=ids[np.isfinite(q[old.FEATURES].to_numpy()[ids]).all(axis=1)]
        if not len(use):continue
        fixed,U,E,bq,bw,be,bn,maxshare=models[(h,name)];qq=q.iloc[use]
        F=qq[['X0','X1','X2']].to_numpy()*cal[H.index(h),TICKERS.index(name)]
        g,a=geometry(F);W=extended(qq,F);X=design(W,E)
        d=old.evaluate(W,E)[:,1:];dp=project_ray(d,g,a)
        assert np.isfinite(X).all() and all(np.isfinite(b).all() for b in (bq,bw,be,bn))
        rq=np.exp(np.sum(X*bq,axis=1));rw=np.maximum(0.,1+np.sum(X*bw,axis=1));re=np.maximum(0.,1+np.sum(X*be,axis=1));rn=np.maximum(0.,1+np.sum(X*bn,axis=1))
        dq=g+rq[:,None]*a;dw=g+rw[:,None]*a
        idx=np.column_stack([old.first_min(np.column_stack([np.zeros(len(use)),x])) for x in (d,dp,dq,dw)])
        narrow=old.first_min(old.evaluate(qq[['u549','v549']].to_numpy(),U))
        equal=old.first_min(np.column_stack([np.zeros(len(use)),g+re[:,None]*a]))
        norm=old.first_min(np.column_stack([np.zeros(len(use)),g+rn[:,None]*a]))
        constant[use]=F[:,fixed];expanded_control[use]=F[np.arange(len(use)),idx[:,0]]
        for j in range(3):V[use,j]=F[np.arange(len(use)),idx[:,j+1]]
        unbounded[use,0]=F[np.arange(len(use)),narrow];unbounded[use,1]=F[:,0]*rq;unbounded[use,2]=F[np.arange(len(use)),equal]
        normalized[use]=F[np.arange(len(use)),norm]
        if 'rv' in qq:
            observed=old.relative(qq.rv.to_numpy(),F)[:,1:]
            for j,pred in enumerate((d,dp,dq,dw)):errors[use,j]=np.sum((pred-observed)**2,axis=1)
            assert (errors[use,1]<=errors[use,0]+1e-12*np.maximum(1.,errors[use,0])).all(),'projection must not increase SSE'
        choices[use]=idx[:,1:];Echoice[use]=idx[:,0];share[use]=maxshare;available[use]=True
    return V,D,constant,expanded_control,unbounded,normalized,available,choices,Echoice,share,errors


def early():
    global CHECK_EXECUTOR
    CHECK_EXECUTOR=True
    old.EARLY_APPROVED=True;old.FINAL_APPROVED=False
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];controls=[];rays=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=old.read_raw(f'{year}-12-31');p=old.pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,D,fixed,E,unbounded,normalized,ok,choice,Echoice,share,errors=decide(q,model)
                rates=np.column_stack([q.B,D,fixed,E,x]);values=old.loss(q.rv.to_numpy()[:,None],rates)
                base,common,constant,control,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                bound=pd.DataFrame(old.loss(q.rv.to_numpy()[:,None],unbounded)).groupby(q.ticker.to_numpy()).mean().mean().to_numpy()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,control=common,v0=constant,diagonal=control))
                    controls.append(dict(branch=branch,block=block,h=h,k=k,loss=bound[j]))
                if block==str(year):
                    for j,rule in zip((1,3,4,5,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**old.decomposition(q,rates[:,j])))
                    for ni,name in enumerate(TICKERS):
                        own=q.ticker.eq(name).to_numpy();use=own&ok;hi=H.index(h)
                        for j,k in enumerate(K):diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n_a=int(model[1][hi,ni]),n_s=int(model[2][hi,ni]),available=int(use.sum()),changed=int((use&(choice[:,j]!=Echoice)).sum()),short=int((use&(choice[:,j]==1)).sum()),day=int((use&(choice[:,j]==2)).sum()),max_share=model[4].get((h,name),(0.,)*8)[-1]))
                    sse=pd.DataFrame(errors).groupby(q.ticker.to_numpy()).mean().mean().to_numpy()
                    normloss=pd.DataFrame(old.loss(q.rv.to_numpy(),normalized)).groupby(q.ticker.to_numpy()).mean().mean().iloc[0]
                    rays.append(dict(branch=branch,h=h,n=len(q),available=int(ok.sum()),**dict(zip(['sse_E','sse_P5','sse_P22','sse_P63'],sse)),q_norm=normloss))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('unbounded',controls),('ray',rays),('FIT_AUDIT',FIT_AUDIT),('COEF',COEFFICIENTS),('sources',old.CLOCK_SOURCES),('component_sources',old.COMPONENT_SOURCES),('INPUTS',old.INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_552/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=old.read_raw(end)
    return raw,old.pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_552/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=old.attach(raw,old.control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V=decide(q.iloc[idx],registered_model(period,cutoff))[0]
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
def forecasts(period,h,n=552):
    assert FINAL_APPROVED and n==552
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H552_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=old.compact519.read(old.DATA/f'krug_552/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_552/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=old.load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[552]=rules
    previous.metrics.audit(552,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[552]=rules;previous.core.binding.retained_baseline(552);previous.metrics.old.rmse_comparison(552)
    for rule in rules:previous.metrics.old.benchmark_tables(552,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_552/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_552.csv',index=False)
    pd.DataFrame(old.INPUTS).to_csv(ROOT/'proverka/INPUTS_552.csv',index=False)
    pd.DataFrame(old.CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_552.csv',index=False)
    pd.DataFrame(old.COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_552.csv',index=False)
    pd.DataFrame(FIT_AUDIT).to_csv(ROOT/'proverka/FIT_AUDIT_552.csv',index=False)
    pd.DataFrame(COEFFICIENTS).to_csv(ROOT/'proverka/COEF_552.csv',index=False)
    print('552 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:
        CHECK_EXECUTOR=True;old.EARLY_APPROVED=True;old.FINAL_APPROVED=True;audit_final()
    else:early()
