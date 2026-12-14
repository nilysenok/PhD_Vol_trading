"""K550 independent weighted optimization, no executor import."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import krug545 as old
from krug545 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,SIGN_AUDIT,SUPPORT,CW,decomposition,standard,standardize,response
OUT=ROOT/'proverka/early_547'
EARLY_APPROVED=False
FINAL_APPROVED=False
SOLVES=[]


def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    return old.read_raw(end)


attach=old.attach
pairs=old.pairs
from scipy.spatial.distance import cdist
from krug546 import matrix
from krug544 import solve
from math import fsum
B_AUDIT=[];PARAMS=[];TRUST=[]
SPLIT=pd.Timedelta(days=126)


def derivatives(X,y,w,b):
    v=np.einsum('ij,j->i',X,b)
    loss=np.sum(w*(y*np.expm1(-v)+v))+11*(b@b)
    g=np.array([np.sum(col*w*(1-y*np.exp(-v))) for col in X.T])+22*b
    return loss,g


def projected(X,y,w,b):
    g=derivatives(X,y,w,b)[1]
    return np.max(abs(b-np.clip(b-g,-1,1)))


def optimize(X,y,w):
    if len(y)<22:return np.zeros(X.shape[1]),0.
    r=minimize(lambda b:derivatives(X,y,w,b),np.zeros(X.shape[1]),method='L-BFGS-B',
               bounds=[(-1.,1.)]*X.shape[1],jac=True,options=dict(ftol=0.,gtol=1.e-13,maxiter=2000,maxls=100))
    b=r.x
    best=(np.inf,b)
    for _ in range(10):
        _,g=derivatives(X,y,w,b)
        pg=np.max(abs(b-np.clip(b-g,-1,1)))
        if pg<best[0]:best=(pg,b)
        if pg<1.e-13:break
        free=~(((b==-1)&(g>0))|((b==1)&(g<0)))
        Xf=X[:,free]
        yy=y*w*np.exp(-np.einsum('ij,j->i',X,b))
        H=np.einsum('ij,ik,i->jk',Xf,Xf,yy)+22*np.eye(free.sum())
        nextb=b.copy();nextb[free]-=np.linalg.solve(H,g[free])
        b=np.clip(nextb,-1,1)
    pg,b=best
    if pg>1.e-9:raise ValueError(('pg failure',len(y),pg))
    return b,pg


def cells(values):
    a,b,c,d,_=values.T
    assert np.all((a+b>0)&(c+d>0))
    return 2*((a+b-5/22)>1.e-12).astype(int)+(a/(a+b)-c/(c+d)>1.e-12)


def density(c,recent):
    nc=np.bincount(c,minlength=4)
    if len(c)<44 or recent.sum()<22:return np.ones(len(c)),nc>0
    freq=(1+np.bincount(c[recent],minlength=4))/(4+recent.sum())
    rel=freq/((1+nc)/(4+len(c)))
    weight=rel[c]
    return weight/weight.mean(),nc>0


def score(c,z,r,a,b):
    assert not np.any(a&b)
    ca=np.bincount(c[a],minlength=4);cb=np.bincount(c[b],minlength=4)
    mass=np.minimum(ca,cb);n=mass.sum()
    empty=(0.,0.,mass>0,np.nan,int(n))
    if n<22:return empty
    scale=[]
    for keep,hist in ((a,ca),(b,cb)):
        use=keep&(mass[c]>0)
        w=mass[c[use]]/hist[c[use]]
        m=np.dot(w,z[use])/n
        center=np.dot(w,r[use])/n
        if center==0:return empty
        scale.append((z[use]-m,r[use]/center,w,m))
    g=solve(*scale[0][:3])
    v,t,w,m=scale[1]
    loss=fsum(w*(t*np.expm1(-g*v)+g*v))
    return (g if loss< -1.e-12 else 0.),m,mass>0,loss,int(n)


def trust(X,landmarks,pos=None):
    k=np.exp(-.5*cdist(X,landmarks,metric='sqeuclidean'))
    if pos is not None:k[np.abs(np.arange(len(X))[:,None]-pos[None,:])<22]=0.
    total=k.sum(axis=1)
    return total/(1+total)


def data(p,cut):
    use=p.tp.lt(cut)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[use]
    return z.loc[np.isfinite(z[CW+['Z','persistent','target_O','target_I']]).all(axis=1)]


def fit(p,cutoff,tag='synthetic'):
    cutoff=pd.Timestamp(cutoff)
    cut0=cutoff-2*SPLIT;mid=cutoff-SPLIT
    base=old.fit(p,cutoff)
    z=data(p,cutoff)
    assert (z.tp>z.date).all() and (z.tp<cutoff).all()
    if len(z) and z.date.min()<cut0:
        origin=old.fit(p,cut0)
        before=origin[2]
        ratio0=z.rv.to_numpy()/old.control_D(z,origin)
    else:
        origin=None;before=np.zeros((3,17),int)
    r=z.rv.to_numpy()/old.control_D(z,base)
    models={}
    for (h,name),ids in z.groupby(['h','ticker']).indices.items():
        hi=H.index(h);i=TICKERS.index(name)
        q=z.iloc[ids];n=len(q)
        assert q.date.is_monotonic_increasing and q.date.is_unique and base[2][hi,i]==n
        if n<22:continue
        kv=dict(end=tag,cut=str(cutoff.date()),h=h,ticker=name,n=n)
        values=q[CW].to_numpy();parameters=base[4][hi,i,:,:2]
        X=matrix(values,parameters);cc=cells(values)
        recent=q.date.ge(mid).to_numpy()
        weights,observed=density(cc,recent)
        beta,pg=optimize(X,r[ids],np.ones(n))
        bw,pw=optimize(X,r[ids],weights) if not np.all(weights==1) else (beta,pg)
        for j in range(5):PARAMS.append(dict(**kv,k=5,j=j,mean=parameters[j,0],std=parameters[j,1],beta=bw[j],pg=pw))
        ess=weights.sum()**2/np.sum(weights*weights)
        n0=before[hi,i]
        frozen=np.zeros_like(parameters);beta0=np.zeros(5)
        g=m=0.;mask=np.zeros(4,bool);loss_b=np.nan;mass=0;po=0.
        if n0>=22:
            frozen=origin[4][hi,i,:,:2]
            X0=matrix(values,frozen)
            rr=ratio0[ids]
            early=q.tp.lt(cut0).to_numpy()
            assert early.sum()==n0
            beta0,po=optimize(X0[early],rr[early],np.ones(n0))
            zz=(X0*beta0).sum(axis=1)
            a=(q.date.ge(cut0)&q.tp.lt(mid)).to_numpy()
            b=q.date.ge(mid).to_numpy()
            g,m,mask,loss_b,mass=score(cc,zz,rr*np.exp(-zz),a,b)
        SOLVES.append(dict(**kv,pg=pg,pg_w=pw,pg0=po))
        B_AUDIT.append(dict(**kv,n0=n0,mass=mass,gamma=g,gain=loss_b if np.isfinite(loss_b) else 0.,matched=bool(np.isfinite(loss_b)),mask=int(mask @ (2**np.arange(4))) if loss_b< -1e-12 else 0,accepted=loss_b< -1e-12))
        pos=np.arange(n-1,-1,-22)
        points=X[pos]
        constant=trust(X,points,pos).mean() if EARLY_APPROVED else np.nan
        models[(h,name)]=(parameters,beta,bw,observed,frozen,beta0,g,m,mask,points,constant,ess)
    return base,models


def predict(q,model,extra=False):
    base,models=model
    C=old.prior.prior.predict(q,base[0])[0][:,1]
    D=old.control_D(q,base)
    ok=np.isfinite(q[CW+['Z']]).all(axis=1).to_numpy()
    aux=np.zeros((len(q),3))
    V=np.repeat(D[:,None],5,axis=1)
    J=D.copy()
    for key,idx in q.groupby(['h','ticker']).indices.items():
        if key not in models:
            aux[idx,0]=base[2][H.index(key[0]),TICKERS.index(key[1])]
            continue
        pa,beta,bw,obs,p0,beta0,g,m,mask,points,constant,ess=models[key]
        i=idx[ok[idx]]
        if not len(i):continue
        values=q[CW].to_numpy()[i]
        cc=cells(values);X=matrix(values,pa)
        z=(X*beta).sum(axis=1)
        J[i]=D[i]*np.exp(z)
        V[i,0]=D[i]*np.exp(np.where(obs[cc],(X*bw).sum(axis=1),0.))
        x0=matrix(values,p0)
        adjust=g*((x0*beta0).sum(axis=1)-m)
        V[i,1]=J[i]*np.exp(np.where(mask[cc],adjust,0.))
        local=trust(X,points)
        V[i,2]=D[i]/(1+local*np.expm1(-z))
        if extra:
            assert EARLY_APPROVED and not FINAL_APPROVED
            V[i,3]=D[i]/(1+constant*np.expm1(-z))
            V[i,4]=D[i]/(1+len(points)/(1+len(points))*np.expm1(-z))
        aux[i,0]=ess;aux[i,1]=g;aux[i,2]=local
    if extra:return V,aux
    return V[:,:3],C,J,np.repeat(ok[:,None],3,axis=1),np.log(V[:,:3]/J[:,None])


def control_D(q,model):
    return old.control_D(q,model[0])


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
            model=fit(p,start,f'{year}-12-31')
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
                    extra,aux=predict(q,model,True)
                    losses=pd.DataFrame(loss(q.rv.to_numpy()[:,None],extra[:,2:])).groupby(q.ticker.to_numpy()).mean().mean()
                    TRUST.append(dict(branch=branch,h=h,n=len(q),local=losses.iloc[0],constant=losses.iloc[1],count=losses.iloc[2]))
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            use=q.ticker.eq(ticker).to_numpy();hi=H.index(h)
                            eligible=use&ok[:,j]
                            count=int(model[0][2][hi,r])
                            if j==0:value=model[1][h,ticker][-1] if count>=22 else count
                            if j==1:value=model[1][h,ticker][6] if count>=22 else 0.
                            if j==2:value=aux[eligible,j].mean() if eligible.any() else 0.
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=count,
                                available=int(eligible.sum()),changed=int((abs(change[eligible,j])>1e-12).sum()),aux=value))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(TRUST).to_csv(OUT/'trust.csv',index=False)
    pd.DataFrame(SOLVES).to_csv(OUT/'solves.csv',index=False)
    pd.DataFrame(PARAMS).to_csv(OUT/'params.csv',index=False)
    pd.DataFrame(B_AUDIT).to_csv(OUT/'transfer.csv',index=False)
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
    assert FINAL_APPROVED and (ROOT/'krug_547/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_547/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff,{'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period])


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
def forecasts(period,h,n=547):
    assert FINAL_APPROVED and n==547
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H547_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_547/{name}_{period}_h{h}.parquet')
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


FINAL_OUT=ROOT/'proverka'
def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_547/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[547]=rules
    previous.metrics.audit(547,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[547]=rules;previous.core.binding.retained_baseline(547);previous.metrics.old.rmse_comparison(547)
    for rule in rules:previous.metrics.old.benchmark_tables(547,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_547/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(PARAMS).to_csv(FINAL_OUT/'PARAMS_547.csv',index=False)
    pd.DataFrame(B_AUDIT).to_csv(FINAL_OUT/'TRANSFER_547.csv',index=False)
    pd.DataFrame(NUMERICAL).to_csv(FINAL_OUT/'NUMERICS_547.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(FINAL_OUT/'INPUTS_547.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(FINAL_OUT/'SOURCES_547.csv',index=False)
    pd.DataFrame(SOLVES).to_csv(FINAL_OUT/'SOLVES_547.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(FINAL_OUT/'COMPONENT_SOURCES_547.csv',index=False)
    pd.DataFrame(SIGN_AUDIT,columns=['end','ticker','date','A','M','Z']).to_csv(FINAL_OUT/'NEAR_ZERO_Z_547.csv',index=False)

    print('547 CHANNELS PASS; separate method fallbacks verified',flush=True)


def collect_independent():
    global previous
    previous=load('krug507')
    for period in ('full','T2019','extended'):
        for h in H:forecasts(period,h)
    pd.DataFrame(ROW_COMPARISONS).to_csv(FINAL_OUT/'INDEPENDENT_NUMERICS_547.csv',index=False)
    pd.DataFrame(B_EXCEEDANCES).to_csv(FINAL_OUT/'INDEPENDENT_B_DIFFERENCES_547.csv',index=False)
    pd.DataFrame(PARAMS).to_csv(FINAL_OUT/'INDEPENDENT_PARAMS_547.csv',index=False)
    pd.DataFrame(SOLVES).to_csv(FINAL_OUT/'INDEPENDENT_SOLVES_547.csv',index=False)
    print(pd.DataFrame(ROW_COMPARISONS).groupby('col')[['exceed','maximum','max_excess']].agg({'exceed':'sum','maximum':'max','max_excess':'max'}).to_string(),flush=True)
    print('Independent replay collection complete; original tolerances unchanged; failures counted explicitly',flush=True)


ROW_COMPARISONS=[]
B_EXCEEDANCES=[]
COLLECT_INDEPENDENT=True

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--early-approved',action='store_true')
    parser.add_argument('--final-approved',action='store_true')
    args=parser.parse_args()
    EARLY_APPROVED=args.early_approved
    FINAL_APPROVED=args.final_approved
    assert EARLY_APPROVED!=FINAL_APPROVED
    if FINAL_APPROVED:
        collect_independent()
        pd.DataFrame(B_AUDIT).to_csv(FINAL_OUT/'TRANSFER_547.csv',index=False)
        assert sum(x['exceed'] for x in ROW_COMPARISONS)==0
        audit_final()
    else:early()
