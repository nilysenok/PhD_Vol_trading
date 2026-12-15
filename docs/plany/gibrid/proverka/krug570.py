"""K573 independent audit. Real prefixes disabled unless explicitly unlocked."""
import argparse
import numpy as np
import pandas as pd
import krug562 as previous_audit
from krug562 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,old
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_570'
common=('eligible16','gap44','first8','last8','all40')
EXTRA={5:common,22:('rise40','persist32'),63:('mean40','second40','gap20')}
WK={k:old.W+common+(() if k==5 else EXTRA[k]) for k in K}
COLS=old.W+common+EXTRA[22]+EXTRA[63]+('x5','x22','x63','t5','t22','t63')
STATES={};COEF=[];SOURCES=old.SOURCES

def select(y,j,i):
    # Axes: window, lexicographically ordered stocks, 28 recipient dates.
    valid=(np.isfinite(y)&np.isfinite(j)&(y>=0)).all(axis=2)
    eligible=valid.copy();eligible[:,i]=False
    sig=np.sign(np.diff(y[:,:,:23],axis=2))
    prod=sig*sig[:,i:i+1]
    a=prod[:,:,:11].sum(2);b=prod[:,:,11:].sum(2)
    low=np.minimum(a,b);total=a+b
    rank=np.lexsort((-total,-low,~eligible),axis=1)
    n=eligible.sum(1)
    cols=np.r_[0:4,-4:0]
    pick=np.take_along_axis(rank,cols+np.where(cols<0,n[:,None],0),axis=1)
    z=np.take_along_axis(low,pick,axis=1)
    top=np.take_along_axis(total,pick,axis=1)
    keep=valid[:,i]&(n>=8)&((z[:,3]!=z[:,4])|(top[:,3]!=top[:,4]))
    rows=np.flatnonzero(keep)
    idx=pick[rows]
    assert not (idx==i).any()
    return rows,idx,n[rows]/16,(z[rows,:4].sum(1)-z[rows,4:].sum(1))/44

def contrast(I,R,x):
    def group(part):
        change=I[:,part,-1].sum(1)-I[:,part,0].sum(1)
        rise=R[:,part].sum(1)>=3
        f=x[:,part]
        dyads=sum(f[:,a]*f[:,b] for a in range(4) for b in range(a+1,4))
        return change,rise,dyads
    a,ca,xa=group(slice(4));b,cb,xb=group(slice(4,8))
    def run(c):return (c[:,1:]&c[:,:-1]).sum(1)
    return (a-b)/4,(run(ca&~cb)-run(cb&~ca))/4,(xa/6-xb/6).mean(1)

def history(y,j,i,dates):
    result=np.full((len(dates),len(COLS)-len(old.W)),np.nan)
    if len(dates)>=28:
        Y,J=(np.lib.stride_tricks.sliding_window_view(v,28,axis=0) for v in (y,j))
        rows,pick,eligible,gap=select(Y,J,i)
        if len(rows):
            last=Y[rows[:,None],pick,-6:]
            jump=J[rows[:,None],pick,-5:]
            I=(jump>0).astype(int);R=np.diff(last,axis=2)>0
            x=np.divide(jump,last[:,:,1:],out=np.zeros_like(jump),where=last[:,:,1:]>0)
            P=contrast(I,R,x)
            t=[0,2,4,6,1,3,5,7]
            ctrl=contrast(I[:,t],R[:,t],x[:,t])
            result[rows+27]=np.column_stack([eligible,gap,I[:,:,0].sum(1)/8,I[:,:,-1].sum(1)/8,
                I.sum((1,2))/40,R.sum((1,2))/40,(R[:,:,1:]&R[:,:,:-1]).sum((1,2))/32,
                x.sum((1,2))/40,(x*x).sum((1,2))/40,
                (x[:,:4].mean((1,2))-x[:,4:].mean((1,2))),*P,*ctrl])
    return pd.DataFrame(result,index=dates,columns=COLS[len(old.W):])

def network(s):
    z=s.copy()
    assert not z.duplicated(['ticker','date']).any()
    z.loc[z.ticker.eq('IRAO')&z.date.eq(BAD),['rv','jump']]=np.nan
    names=sorted(z.ticker.unique())
    y,j=[z.pivot(index='date',columns='ticker',values=c)[names] for c in ('rv','jump')]
    out={}
    for i,t in enumerate(names):
        dates=pd.DatetimeIndex(z.loc[z.ticker.eq(t),'date']).sort_values()
        out[t]=history(y.loc[dates].to_numpy(float),j.loc[dates].to_numpy(float),i,dates)
    return out
def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    _,s=old.prev.last.STATES[id(raw)]
    STATES[id(raw)]=network(s)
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
    return dict(r=r,source=use[cols].to_numpy())

def basis(Z):
    assert np.isfinite(Z).all()
    U,s,V=np.linalg.svd(Z,full_matrices=False)
    keep=s>1e-10*max(1.,s.max(initial=0.))
    return U[:,keep],s[keep],V[keep]

def ax(m,b):
    return np.einsum("ij,j->i",m,b)

def pseudoinverse(svd,x):
    U,s,V=svd
    return ax(V.T,ax(U.T,x)/s)

def supported(V,X):
    dist=np.linalg.norm(X-np.einsum("ij,jk->ik",np.einsum("ij,kj->ik",X,V),V),axis=1)
    return dist<=1e-9*np.maximum(1.,np.linalg.norm(X,axis=1))

def nuisance(W,x):
    svd=basis(W)
    a=pseudoinverse(svd,x)
    q=x-ax(W,a)
    live=np.linalg.norm(q)>1.e-10*max(1.,np.linalg.norm(x))
    return a,q,live,svd[-1]

def functional(Z,r):
    U,s,V=sv=basis(Z)
    if not len(s):return np.zeros(Z.shape[1]),0.,V
    # Minimize in the orthogonal basis by a damped Newton step.
    penalty=22./len(r);x=np.zeros(len(s))
    for _ in range(90):
        g=ax(U,x)
        pr=r*np.exp(-g)
        gradient=ax(U.T,1-pr+penalty*g)
        H=np.einsum("ni,nj->ij",U,pr[:,None]*U)+penalty*np.eye(len(s))
        step=np.linalg.solve(H,gradient)
        if np.linalg.norm(step)<=3e-15*max(1.,np.linalg.norm(x)):break
        u=ax(U,step)
        frac=1.
        dec=step@gradient
        # Exact difference expressed around the current predicted log-level.
        while True:
            d=frac*u
            if np.max(abs(d))<1.e-5:break
            if np.max(d)<500 and np.sum(pr*np.expm1(d)-d+penalty*d*(d*.5-g))<=-.0001*frac*dec:break
            frac*=.5
            assert frac>1.e-20
        x-=frac*step
    b=ax(V.T,x/s);g=ax(Z,b)
    err=np.max(abs(ax(U.T,1-r*np.exp(-g)+penalty*g)),initial=0)
    assert err<=1e-9*max(1.,np.linalg.norm(r))
    return b,err,V

def slope(q,r,d,t):
    v=r*np.exp(-d*q)
    return q@(1-v)+22*(d-t),22+(q*q)@v

def joint(data,shared):
    if not data:return np.array([]),0.,np.array([])
    # Eliminate theta exactly. The free Hessian is diagonal minus a rank-one term.
    m=len(data);ds=np.zeros(m);scale=1./(1+m) if shared else 0.
    for _ in range(80):
        t=ds.sum()*scale
        grad,H=np.array([slope(q,r,d,t) for d,(q,r) in zip(ds,data)]).T
        err=abs(ds-np.clip(ds-grad/H,-1,1))
        if err.max()<3.e-15:break
        fixed=((ds==1)&(grad<=0))|((ds==-1)&(grad>=0))
        free=~fixed
        inv=1/H[free]
        a=(grad[free]@inv)/(1-22*scale*inv.sum())
        step=ds.copy()
        step[free]=np.clip(ds[free]-inv*(grad[free]+22*scale*a),-1,1)
        if (step-ds)@grad>=0:step=np.clip(ds-grad/H,-1,1)
        diff=step-ds
        f=1.
        while np.max(abs(f*diff))>1.e-5:
            new=ds+f*diff
            change=11*((new@new-ds@ds)-scale*(new.sum()**2-ds.sum()**2))
            for d,e,(q,r) in zip(ds,new,data):
                move=(e-d)*q
                change+=np.sum(r*np.exp(-d*q)*np.expm1(-move)+move)
            if change<=.0001*f*(diff@grad):break
            f*=.5
        ds=np.clip(ds+f*diff,-1,1)
    else:raise ArithmeticError('Newton box')
    assert err.max()<=1.e-10 and abs(t)<=1.
    return ds,t,err

def estimate(info,k,name):
    src=info['source'];r=info['r']
    cols=list(range(src.shape[1]-2))
    if name!='V' or k==63:cols.append(-1 if name=='T' else -2)
    X,norm=old.prev.design(src[:,cols])
    c=dict(param=norm,r=r,live=False,prior=0.,err=0.)
    if k==5:
        b,err,V=functional(X,r)
        c.update(beta=b,err=err,V=V,Z=X,live=name!='V' and nuisance(X[:,:-1],X[:,-1])[2])
    elif k==22 and name=='V':c.update(beta=np.empty(0))
    else:
        W=X[:,:-1];x=X[:,-1];a,q,live,V=nuisance(W,x)
        c.update(beta=np.r_[a,0.],q=q,range=(q.min(),q.max()),live=live,V=V,Z=W,x=x)
    return c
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
                job['co'][k,name]=estimate(info,k,name)
    for h in sorted({h for h,t in jobs}):
        for k in (22,63):
            for name in ('P','T','V'):
                if k==22 and name=='V':continue
                collection=[job['co'][k,name] for (hh,t),job in jobs.items() if h==hh and (k,name) in job['co']]
                live=[c for c in collection if c['live']]
                d,t,err=joint([(c['q'],c['r']) for c in live],k==63 and name!='V')
                for c in collection:c['prior']=t
                for c,z,e in zip(live,d,err):
                    c['beta'][-1]=z;c['err']=e
    for (h,t),job in jobs.items():
        for (k,name),c in job['co'].items():
            beta=c['beta'];err=c['err']
            rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=c['prior'],rank=len(c.get('V',())),live=c['live'],norm_r=np.linalg.norm(c['r']))
            rec.update({f'b{j}':beta[j] if j<len(beta) else np.nan for j in range(17)});COEF.append(rec)
    return base,jobs,counts

def shift(c,k,name,table):
    if k==22 and name=='V':return np.zeros(len(table))
    cols=list(range(table.shape[1]-2))
    if k==63 or name!='V':cols.append(-1 if name=='T' else -2)
    X=old.prev.design(table[:,cols],c['param'])[0]
    b=c['beta']
    if k==5:
        g=ax(X,b);W=X
    else:
        W=X[:,:-1]
        q=np.clip(X[:,-1]-ax(W,b[:-1]),*c['range'])
        g=q*b[-1]
    g[~supported(c['V'],W)]=0.
    assert np.isfinite(g).all()
    return g

def diagnostic(c):
    return c['beta'][-1] if c['live'] else 0.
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
                a=shift(job['co'][k,name],k,name,x[good])
                arg[ii,j,col]=a
                dest[ii,j]=I0[ii]*np.exp(np.clip(a,-1.,1.))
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
                            active=own&Aok[:,j];coeff=np.nan if job is None or (k,'P') not in job['co'] else diagnostic(job['co'][k,'P'])
                            rec=dict(branch=branch,h=h,ticker=t,k=k,n=model[2][h,t],eligible=0 if job is None else job['available'][k],available=int(active.sum()),beta=coeff,sign=(0 if abs(coeff)<=1e-12 else np.sign(coeff)))
                            for name,other in [('changed',AI),('changed_v',AV[:,j]),('changed_t',AT[:,j])]:
                                rec[name]=int((active&(abs(np.log(AX[:,j]/other))>1e-12)).sum())
                            for col,name in enumerate('pvt'):
                                u=abs(fl[active,j,col])
                                rec['outer_'+name]=int((u>=1).sum())
                                rec['max_'+name]=float(np.max(u,initial=0))
                            diagnostics.append(rec)
            print('EARLY570',branch,block,flush=True)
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
        for c in job['co'].values():
            for key in ('r','Z','q','x'):c.pop(key,None)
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
def forecasts(period,h,n=570):
    assert FINAL_APPROVED and n==570
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H570_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready570']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_570.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H570_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_570.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H570_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready570.to_numpy()
                wait(DATA/f'krug_570/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_570/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent570',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_570.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_570.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_570.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_570/CHANNELS.csv')
    previous.metrics.old.RULES[570]=rules
    previous.metrics.audit(570,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[570]=rules;previous.core.binding.retained_baseline(570);previous.metrics.old.rmse_comparison(570)
    for rule in rules:previous.metrics.old.benchmark_tables(570,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_570/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_570.csv',index=False)
    print('PASS independent570 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
