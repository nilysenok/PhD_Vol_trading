"""K570 independent audit. Real prefixes disabled unless explicitly unlocked."""
import argparse
import numpy as np
import pandas as pd
import krug562 as previous_audit
from krug562 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,old
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_567'
EXTRA={5:('age5','entry5','last5','activity5','coverage5','average5'),
       22:('weight22','pre22','post22','variance22','last22','coverage22'),
       63:('age63','entry63','last63','activity63','coverage63','average63',
           'diff63','activityVar63','diffVar63')}
WK={k:old.W+EXTRA[k] for k in K}
COLS=old.W+sum((EXTRA[k]+(f'x{k}',f't{k}') for k in K),())
STATES={};COEF=[];SOURCES=old.SOURCES

def peers(s):
    """Include observed zero Y. Add no dates. Rely only on peer totals of this exact day."""
    assert not s.duplicated(['ticker','date']).any()
    assert np.isfinite(s[['rv','jump']]).all().all() and (s.rv>=s.jump).all() and (s.jump>=0).all()
    z=s.sort_values(['ticker','date']).reset_index(drop=True).copy()
    bad=z.ticker.eq('IRAO')&z.date.eq(BAD)
    z['event']=(z.jump>0).astype(float).mask(bad)
    z['fraction']=(z.jump/z.rv.replace(0.,np.nan)).fillna(0.).mask(bad)
    grouped=z.groupby('date').event
    count=grouped.transform('count')-z.event.notna().astype(int)
    z['p']=(count/16).mask(bad)
    z['m']=((grouped.transform('sum')-z.event)/count.where(count>=2)).mask(bad)
    assert count.between(0,16).all()
    return {t:b.set_index('date')[['event','fraction','m','p']] for t,b in z.groupby('ticker')}

def covariances(a,b):
    # Each row represents one complete list of transitions. Reverse A only.
    assert a.shape==b.shape and a.ndim==2 and a.shape[1]>=3
    assert np.isfinite(a).all() and np.isfinite(b).all()
    mu=a.mean(1);nu=b.mean(1)
    ca=a-mu[:,None];cb=b-nu[:,None]
    ca[np.ptp(a,axis=1)==0]=0
    cb[np.ptp(b,axis=1)==0]=0
    return mu,nu,(ca**2).mean(1),(cb**2).mean(1),(ca*cb).mean(1),(ca[:,::-1]*cb).mean(1)

def history(day):
    events,frac,m,p=day[['event','fraction','m','p']].to_numpy().T
    n=len(events)
    result={k:np.full((n,len(EXTRA[k])+2),np.nan) for k in K}
    if n>=23:
        slabs=np.lib.stride_tricks.sliding_window_view(events,23)
        widths=np.lib.stride_tricks.sliding_window_view(m,23)
        usable=np.isfinite(slabs).all(1)&np.isfinite(widths).all(1)
        origins=slabs[:,:-1]==0
        count=origins.sum(1)
        for size in np.unique(count[usable&(count>=3)]):
            rows=np.flatnonzero(usable&(count==size))
            rr,cc=np.where(origins[rows])
            src=(rows[rr]+cc).reshape(len(rows),size)
            assert np.all(events[src]==0) and np.all(src+1<=rows[:,None]+22)
            mu,nu,va,_,cov,rev=covariances(m[src],events[src+1])
            result[22][rows+22]=np.column_stack([count[rows]/22,mu,nu,va,m[rows+22],p[src].mean(1),cov,rev])
    # Locate the preceding non-active observation. After an unknown status
    # a new series is left-censored until an explicit zero is observed.
    u=np.arange(n)
    prior=np.maximum.accumulate(np.where(events!=1,u,-1))
    entered=(events==1)&(prior>=0)&(events[prior]==0)
    age=u-prior
    for a in np.unique(age[entered]):
        end=np.flatnonzero(entered&(age==a))
        slots=end[:,None]-np.arange(a-1,-1,-1)
        avail=np.isfinite(m[slots]).all(1)
        end=end[avail];slots=slots[avail]
        if not len(end):continue
        y=m[slots];x=frac[slots]
        assert (events[slots]==1).all() and (events[slots[:,0]-1]==0).all()
        log_age=np.log1p(a)
        common=np.column_stack([np.full(len(end),log_age),y[:,0],y[:,-1],y.mean(1),p[slots].mean(1),x.mean(1)])
        result[5][end]=np.column_stack([common,log_age*(y[:,-1]-y[:,0]),log_age*(y[:,-1]+y[:,0])/2])
        if a>=4:
            _,nu,va,vb,cov,rev=covariances(y[:,:-1],np.diff(x,axis=1))
            np.testing.assert_allclose(nu,(x[:,-1]-x[:,0])/(a-1),rtol=1e-12,atol=1e-14)
            result[63][end]=np.column_stack([common,nu,va,vb,cov,rev])
    cols=COLS[len(old.W):]
    return pd.DataFrame(np.column_stack([result[k] for k in K]),index=day.index,columns=cols)

def read_raw(end):
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end)
    _,s=old.prev.last.STATES[id(raw)]
    STATES[id(raw)]={t:history(d) for t,d in peers(s).items()}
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
    return dict(w=w,z=z,source=use[cols].to_numpy(),qtr=use.tp.dt.to_period("Q").astype("int64").to_numpy(),ratio=r)

def summaries(r,q,qtr):
    _,labels,n=np.unique(qtr,return_inverse=True,return_counts=True)
    gram=np.bincount(labels,weights=r*q*q)
    right=np.bincount(labels,weights=q*(r-1))
    return n,right,gram

def drop_quarter(n,g,h):
    if len(n)==0 or n.sum()-n.max()<22:return 0.
    full=np.clip(g.sum()/(22+h.sum()),-1,1)
    removed=np.clip((g.sum()-g)/(22+h.sum()-h),-1,1)
    influence=abs(removed-full)
    return removed[np.flatnonzero(influence.max()-influence<=1e-12)[0]]

def worst(n,g,h):
    u=g*(n.sum()/n)
    v=22+h*(n.sum()/n)
    if np.min(u)<=0<=np.max(u):return 0.
    sign=np.sign(u[0]);u=abs(u)
    # First method: derivative bracketing on the upper envelope.
    lo,hi=0.,1.
    for _ in range(64):
        mid=(lo+hi)/2
        k=np.argmax(v*(mid/2)-u)
        if v[k]*mid<u[k]:lo=mid
        else:hi=mid
    ans=(lo+hi)/2
    # Second method: minimise among vertices, intersections and boundaries.
    i,j=np.triu_indices(len(u),k=1)
    live=v[i]!=v[j];i=i[live];j=j[live]
    cross=2*(u[i]-u[j])/(v[i]-v[j])
    candidate=np.unique(np.clip(np.r_[0.,1.,u/v,cross],0,1))
    costs=candidate*(candidate[:,None]*(v[None,:]/2)-u[None,:]).max(1)
    # Nearly coincident quadratic values can tie at machine precision.
    # Require a stationary candidate within tolerance, not just a small cost difference.
    close=np.abs(candidate-ans)<=1e-10
    assert close.any() and np.min(costs[close])<=np.min(costs)+1e-13*max(1,abs(np.min(costs)))
    return sign*ans

def gradient(d,r,q):
    return np.sum(q*(1-r*np.exp(-d*q)))+22*d

def exact(r,q):
    if gradient(-1.,r,q)>=0:return -1.
    if gradient(1.,r,q)<=0:return 1.
    if gradient(0.,r,q)==0:return 0.
    lo,hi=-1.,1.
    for _ in range(64):
        mid=(lo+hi)/2
        if gradient(mid,r,q)<0:lo=mid
        else:hi=mid
    ans=(lo+hi)/2
    assert abs(gradient(ans,r,q))<=1e-12*max(1,np.sum(abs(q)*(1+r)))
    return ans

def action(k,r,q,qtr):
    assert np.isfinite(r).all() and (r>=0).all() and np.isfinite(q).all()
    if k==63:d=exact(r,q)
    else:
        n,g,h=summaries(r,q,qtr)
        d=drop_quarter(n,g,h) if k==5 else worst(n,g,h)
    assert abs(d)<=1.
    return 0. if abs(d)<=1e-12 else d

def mul(X,y):return np.einsum('ij,j->i',X,y)

def calibrate(info,k):
    src=info['source'];w=info['w']
    W,param=old.prev.design(src[:,list(range(src.shape[1]-2))])
    M=np.einsum('ij,ik->jk',W,W*w[:,None])
    def solve(y):
        return previous_audit.solve(M,np.einsum('ij,i->j',W,w*y),0.)
    theta,err=solve(info['z'])
    z=mul(W,theta)
    r=info['ratio']/np.exp(2*np.arcsinh(z))
    out={'V':(param,theta,err,0.)}
    for name,i in [('P',-2),('T',-1)]:
        col,xparam=old.prev.design(src[:,[i]])
        x=col[:,0];a,err=solve(x)
        residual=x-mul(W,a)
        check=np.einsum('ij,i->j',W,w*residual)
        assert np.max(abs(check-22*a))<=1e-9*max(1.,np.max(abs(np.einsum('ij,i->j',W,w*x))))
        d=action(k,r,np.tanh(residual),info['qtr'])
        out[name]=(xparam,np.r_[a,d],err,0.)
    return out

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
            for name,spec in calibrate(info,k).items():
                param,beta,err,_=spec
                job['co'][k,name]=spec
                rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=0.)
                rec.update({f'b{j}':beta[j] if j<len(beta) else np.nan for j in range(17)});COEF.append(rec)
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
            param,theta,_,_=job['co'][k,'V']
            W=old.prev.design(x[good][:,list(range(x.shape[1]-2))],param)[0]
            z=mul(W,theta)
            V[ii,j]=I0[ii]*np.exp(2*np.arcsinh(z))
            arg[ii,j,1]=z
            for col,name,dest,kx in [(0,'P',P,-2),(2,'T',T,-1)]:
                xparam,coef,_,_=job['co'][k,name]
                xx=old.prev.design(x[good][:,[kx]],xparam)[0][:,0]
                b=coef[-1]*np.tanh(xx-mul(W,coef[:-1]))
                dest[ii,j]=V[ii,j]*np.exp(b)
                arg[ii,j,col]=np.where(b==0,z,np.sinh(np.arcsinh(z)+b/2))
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
            print('EARLY567',branch,block,flush=True)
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
def forecasts(period,h,n=567):
    assert FINAL_APPROVED and n==567
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H567_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready567']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_567.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H567_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_567.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H567_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready567.to_numpy()
                wait(DATA/f'krug_567/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_567/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent567',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_567.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_567.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_567.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_567/CHANNELS.csv')
    previous.metrics.old.RULES[567]=rules
    previous.metrics.audit(567,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[567]=rules;previous.core.binding.retained_baseline(567);previous.metrics.old.rmse_comparison(567)
    for rule in rules:previous.metrics.old.benchmark_tables(567,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_567/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_567.csv',index=False)
    print('PASS independent567 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
