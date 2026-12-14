"""K549 independent L-BFGS-B plus coordinate polishing, no executor import."""
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import krug545 as old
from krug545 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,SIGN_AUDIT,SUPPORT,CW,decomposition,standard,standardize,response
OUT=ROOT/'proverka/early_546'
EARLY_APPROVED=False
FINAL_APPROVED=False
SOLVES=[]
SOURCE_END={}
COLLECT_INDEPENDENT=False
FROZEN_REPLAY=False
FROZEN_PARAMS=None
ROW_COMPARISONS=[]
B_EXCEEDANCES=[]
FITPARAMS=[]


def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    SOURCE_END[id(raw)]=end
    return raw


attach=old.attach
def pairs(raw):
    p=old.pairs(raw)
    p.attrs["source_end"]=SOURCE_END.get(id(raw),"synthetic")
    return p


def objective(X,r,beta):
    eta=(X*beta).sum(axis=1)
    q=r*np.exp(-eta)
    f=np.sum(r*np.expm1(-eta)+eta)+11*np.sum(beta**2)
    g=(X*(1-q)[:,None]).sum(axis=0)+22*beta
    return f,g


def hessian(X,r,beta):
    q=r*np.exp(-(X*beta).sum(axis=1))
    return np.array([[np.sum(q*X[:,j]*X[:,k]) for k in range(X.shape[1])] for j in range(X.shape[1])])+22*np.eye(X.shape[1])


def projected(X,r,beta):
    g=objective(X,r,beta)[1]
    return float(np.max(abs(beta-np.clip(beta-g,-1,1))))


def joint(X,r):
    p=X.shape[1]
    if len(r)<22:return np.zeros(p),0.
    result=minimize(lambda b:objective(X,r,b),np.zeros(p),jac=True,method='L-BFGS-B',bounds=[(-1.,1.)]*p,
        options={'gtol':1e-12,'ftol':0.,'maxiter':2000,'maxls':100})
    b=result.x.copy()
    # Independent coordinate roots polish a possible f-precision stopping point.
    for cycle in range(2000):
        pg=projected(X,r,b)
        if pg<=2e-12:
            SOLVES.append(dict(n=len(r),p=p,pg=pg,polish=cycle,lbfgs_success=bool(result.success)))
            return b,pg
        for j in range(p):
            x=X[:,j]
            if not np.any(x):b[j]=0.;continue
            rest=(X*b).sum(axis=1)-x*b[j]
            def gh(t):
                q=r*np.exp(-rest-t*x)
                return np.sum(x*(1-q))+22*t,np.sum(x*x*q)+22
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
    raise RuntimeError(f'joint failed convergence pg={projected(X,r,b)} n={len(r)} p={p}')


def transform63(values):
    a,b,c,d,M=values.T
    return np.column_stack([a+b-c-d,a-b+c-d,M])


def matrix(values,params):
    return np.column_stack([standardize(values[:,j],params[j]) for j in range(values.shape[1])])


def fit(p,cutoff):
    legacy=old.fit(p,cutoff)
    params5=legacy[4][:,:,:,:2].copy()
    end=p.attrs.get("source_end")
    cut=str(pd.Timestamp(cutoff).date())
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[use]
    complete=np.isfinite(z[CW+['Z','persistent','target_O','target_I']]).all(axis=1).to_numpy()
    z=z.loc[complete];D=old.control_D(z,legacy)
    params63=np.zeros((3,17,3,2));coeff=[np.zeros((3,17,5)),np.zeros((3,17,5)),np.zeros((3,17,3))];pg=np.zeros((3,17,3))
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);ni=TICKERS.index(name);q=z.iloc[ids];n=len(q)
        assert n==legacy[2][hi,ni]
        if FROZEN_REPLAY:
            for k,dim in ((5,5),(22,5),(63,3)):
                rows=FROZEN_PARAMS.loc[(end,cut,h,name,k)].sort_index()
                np.testing.assert_array_equal(rows.index,np.arange(dim))
                j=K.index(k)
                coeff[j][hi,ni]=rows.beta.to_numpy()
                pg[hi,ni,j]=rows.pg.iloc[0]
                if k==63:params63[hi,ni]=rows[['mean','std']].to_numpy()
                elif k==5:params5[hi,ni]=rows[['mean','std']].to_numpy()
                else:np.testing.assert_array_equal(rows[['mean','std']],params5[hi,ni])
            continue
        if n<22:continue
        values=q[CW].to_numpy();parameters=params5[hi,ni]
        X=matrix(values,parameters);r=q.rv.to_numpy()/D[ids]
        U=D[ids].copy()
        for j in (4,3,2,1,0):
            g=response(X[:,j],q.rv.to_numpy()/U,np.ones(n),True) if parameters[j,1]>0 else 0.
            coeff[0][hi,ni,j]=g;U*=np.exp(g*X[:,j])
        pg[hi,ni,0]=projected(X,r,coeff[0][hi,ni])
        coeff[1][hi,ni],pg[hi,ni,1]=joint(X,r)
        transformed=transform63(values)
        params63[hi,ni]=np.array([standard(transformed[:,j]) for j in range(3)])
        X63=matrix(transformed,params63[hi,ni])
        coeff[2][hi,ni],pg[hi,ni,2]=joint(X63,r)
    for hi,h in enumerate(H):
        for ni,name in enumerate(TICKERS):
            for j,k in enumerate(K):
                param=params63[hi,ni] if k==63 else params5[hi,ni]
                for coordinate in range(len(param)):
                    FITPARAMS.append(dict(end=end,cut=cut,h=h,ticker=name,k=k,j=coordinate,mean=param[coordinate,0],std=param[coordinate,1],beta=coeff[j][hi,ni,coordinate],pg=pg[hi,ni,j]))
    return legacy,params63,coeff,pg,params5


def predict(q,model):
    legacy,params63,coef,pg,params5=model
    _,C,U,_,_=old.predict(q,legacy);D=old.control_D(q,legacy)
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    values=q[CW].to_numpy();valid=np.isfinite(q[CW+['Z']]).all(axis=1).to_numpy()
    parameters=params5[idx]
    X=np.zeros_like(values)
    for j in range(5):
        use=valid&(parameters[:,j,1]>0)
        X[use,j]=np.tanh((values[use,j]-parameters[use,j,0])/parameters[use,j,1])
    target=transform63(values);X63=np.zeros_like(target);pa=params63[idx]
    for j in range(3):
        use=valid&(pa[:,j,1]>0)
        X63[use,j]=np.tanh((target[use,j]-pa[use,j,0])/pa[use,j,1])
    shift=np.column_stack([(X*coef[0][idx]).sum(axis=1),(X*coef[1][idx]).sum(axis=1),(X63*coef[2][idx]).sum(axis=1)])
    shift[~valid]=0.
    V=D[:,None]*np.exp(shift)
    return V,C,U,np.repeat(valid[:,None],3,axis=1),np.log(V/U[:,None])


def control_D(q,model):return old.control_D(q,model[0])


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];placebos=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,c,i,ok,change=predict(q,model)
                rates=np.column_stack([q.B,c,i,x])
                values=loss(q.rv.to_numpy()[:,None],rates)
                base,common,personal,*m=pd.DataFrame(values).groupby(q.ticker.to_numpy()).mean().mean().tolist()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),
                        zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=base,model=m[j],delta=m[j]-base,
                        control=common,v0=float(pd.DataFrame(loss(q.rv.to_numpy()[:,None],np.column_stack([q.B,c,control_D(q,model),x]))).groupby(q.ticker.to_numpy()).mean().mean().iloc[2]),diagonal=personal))
                if block==str(year):
                    for j,rule in enumerate(['C','I','P5','P22','P63']):
                        out=decomposition(q,rates[:,j+1])
                        np.testing.assert_allclose(out['total'],[common,personal,*m][j],rtol=1e-13,atol=1e-14)
                        parts.append(dict(branch=branch,h=h,rule=rule,**out))
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            use=q.ticker.eq(ticker).to_numpy();hi=H.index(h)
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(model[0][2][hi,r]),active=int(np.sum(abs(model[2][j][hi,r])>=1-1e-10)),
                                available=int(ok[use,j].sum()),changed=int((abs(change[use,j])>1e-12).sum()),pg=model[3][hi,r,j]))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(OUT/'component_sources.csv',index=False)
    pd.DataFrame(SIGN_AUDIT,columns=['end','ticker','date','A','M','Z']).to_csv(OUT/'near_zero_Z.csv',index=False)
    pd.DataFrame(SUPPORT).to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_546/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_546/REZ.csv').is_file()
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
def forecasts(period,h,n=546):
    assert FINAL_APPROVED and n==546
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H546_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_546/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            if not COLLECT_INDEPENDENT:
                np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
                continue
            delta=abs(p[col].to_numpy()-saved[col].to_numpy());limit=1e-14+1e-12*abs(saved[col].to_numpy())
            exceed=delta>limit
            ROW_COMPARISONS.append(dict(period=period,h=h,k=k,col=col,n=len(p),exceed=int(exceed.sum()),maximum=float(delta.max()),max_excess=float(np.maximum(delta-limit,0.).max())))
            if col=='B':
                for ii in np.flatnonzero(exceed):
                    row={key:p.iloc[ii][key] for key in ('ticker','date','tp')}
                    B_EXCEEDANCES.append(dict(period=period,h=h,k=k,**row,own=p[col].iloc[ii],saved=saved[col].iloc[ii],delta=delta[ii],limit=limit[ii]))
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_546/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[546]=rules
    previous.metrics.audit(546,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[546]=rules;previous.core.binding.retained_baseline(546);previous.metrics.old.rmse_comparison(546)
    for rule in rules:previous.metrics.old.benchmark_tables(546,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_546/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_546.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_546.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_546.csv',index=False)
    pd.DataFrame(SOLVES,columns=['n','p','pg','polish','lbfgs_success']).to_csv(ROOT/'proverka/SOLVES_546.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_546.csv',index=False)
    pd.DataFrame(SIGN_AUDIT,columns=['end','ticker','date','A','M','Z']).to_csv(ROOT/'proverka/NEAR_ZERO_Z_546.csv',index=False)

    print('546 CHANNELS PASS; separate method fallbacks verified',flush=True)


def collect_independent():
    global previous
    previous=load('krug507')
    for period in ('full','T2019','extended'):
        for h in H:forecasts(period,h)
    pd.DataFrame(ROW_COMPARISONS).to_csv(ROOT/'proverka/INDEPENDENT_NUMERICS_546.csv',index=False)
    pd.DataFrame(B_EXCEEDANCES).to_csv(ROOT/'proverka/INDEPENDENT_B_DIFFERENCES_546.csv',index=False)
    pd.DataFrame(FITPARAMS).to_csv(ROOT/'proverka/INDEPENDENT_PARAMS_546.csv',index=False)
    pd.DataFrame(SOLVES,columns=['n','p','pg','polish','lbfgs_success']).to_csv(ROOT/'proverka/INDEPENDENT_SOLVES_546.csv',index=False)
    print(pd.DataFrame(ROW_COMPARISONS).groupby('col')[['exceed','maximum','max_excess']].agg({'exceed':'sum','maximum':'max','max_excess':'max'}).to_string(),flush=True)
    print('Independent replay collection complete; original tolerances unchanged; failures counted explicitly',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument('--collect-independent',action='store_true');parser.add_argument('--frozen-replay',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    COLLECT_INDEPENDENT=args.collect_independent;FROZEN_REPLAY=args.frozen_replay
    if FROZEN_REPLAY:
        assert FINAL_APPROVED and not COLLECT_INDEPENDENT
        source=ROOT/'precision_546/params.csv'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==(ROOT/'proverka/PARAMS_SOURCE_SHA_546.txt').read_text().strip()
        checks=pd.read_csv(ROOT/'proverka/PARAMS_KKT_546.csv')
        assert len(checks)==14535 and checks.loc[checks.k.ne(5),'pg'].le(1e-9).all()
        FROZEN_PARAMS=pd.read_csv(ROOT/'precision_546/params.csv',dtype={'end':str,'cut':str},float_precision='round_trip').set_index(['end','cut','h','ticker','k','j']).sort_index()
    if COLLECT_INDEPENDENT:
        assert FINAL_APPROVED
        collect_independent()
    elif FINAL_APPROVED:audit_final()
    else:early()
