"""K574 independent audit. Real prefixes disabled unless explicitly unlocked."""
import argparse
import numpy as np
import pandas as pd
import krug562 as previous_audit
from krug562 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,old
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_571'
import krug560 as mass
common=('log_delta','M','N','age','net','mean_o')
EXTRA={5:(),22:('reversal','duration_mean','duration_second','mean_sign'),63:('duration_mean','duration_second','overshoot_second')}
WK={k:mass.W+common+EXTRA[k] for k in K}
NEW=tuple(dict.fromkeys(common+EXTRA[22]+EXTRA[63]+('x5','x22','x63','t5','t22','t63')))
COLS=mass.W+NEW
STATES={};COEF=[];SOURCES=[]

def quantize(a):return np.rint(np.asarray(a,float)*1e10)/1e10

def longest(bars):
    stamp=pd.DatetimeIndex(bars.timestamp)
    assert stamp.is_unique and stamp.is_monotonic_increasing
    price=bars.close.to_numpy(float)
    assert np.isfinite(price).all() and (price>0).all()
    if not len(stamp):return np.empty(0)
    assert (stamp.normalize()==stamp[0].normalize()).all()
    breaks=np.r_[0,np.flatnonzero(np.diff(stamp.asi8)!=600_000_000_000)+1,len(stamp)]
    lengths=np.diff(breaks);i=int(np.argmax(lengths))
    return price[breaks[i]:breaks[i+1]]

def exits(price,delta):
    price=np.asarray(price,float)
    assert np.isfinite(price).all() and (price>0).all() and np.isfinite(delta) and delta>0
    durations=[];signs=[];overs=[];center=0
    for k in range(1,len(price)):
        move=np.log(price[k]/price[center])
        if abs(move)>=delta:
            durations.append(k-center);signs.append(1 if move>0 else -1)
            overs.append(1-delta/abs(move));center=k
    return np.array(durations,dtype=int),np.array(signs,dtype=int),np.array(overs),len(price)-1-center

def measures(length,sign,overs,M,delta,net):
    n=len(length);out={c:np.nan for c in NEW}
    if n<2:return out
    S=int(sum(length));a=np.log1p(length.astype(float))
    out.update(log_delta=np.log(delta),M=M,N=n,age=M-S,net=net,mean_o=overs.mean(),
               duration_mean=a.mean(),duration_second=np.mean(a*a),overshoot_second=np.mean(overs*overs),
               x5=n*sum(int(l)**2 for l in length)/(S*S)-1,t5=(n-1)*(S-n)/(S*(n+1)))
    change=sign[1:]!=sign[:-1];b=a[1:]
    if change.any() and (~change).any():
        rotated=np.roll(change,-1)
        out.update(reversal=change.mean(),mean_sign=sign.mean(),
                   x22=b[change].mean()-b[~change].mean(),t22=b[rotated].mean()-b[~rotated].mean())
    # P22 duration moments use j=2..N, while P63 uses all N.
    # Separate columns prevent one experiment's moments overwriting the other.
    out['duration22_mean']=b.mean();out['duration22_second']=np.mean(b*b)
    if np.ptp(a)==0 or np.ptp(overs)==0:out.update(x63=0.,t63=0.)
    else:
        da=a-a.mean();do=overs-overs.mean()
        out.update(x63=np.mean(da*do),t63=np.mean(da*np.roll(do,-1)))
    return {k:float(quantize(v)) for k,v in out.items()}

# P22 has moments of durations j=2..N, not of all completed durations.
EXTRA[22]=('reversal','duration22_mean','duration22_second','mean_sign')
WK={k:mass.W+common+EXTRA[k] for k in K}
NEW=tuple(dict.fromkeys(common+EXTRA[22]+EXTRA[63]+('x5','x22','x63','t5','t22','t63')))
COLS=mass.W+NEW

def daily(bars,source,ticker):
    stamp=pd.DatetimeIndex(bars.timestamp)
    assert stamp.is_unique and stamp.is_monotonic_increasing
    assert np.isfinite(bars.close).all() and bars.close.gt(0).all()
    days={d:b for d,b in bars.groupby(bars.timestamp.dt.normalize(),sort=False)}
    dates=pd.DatetimeIndex(source.date);assert dates.is_unique and dates.is_monotonic_increasing
    out=pd.DataFrame(np.nan,index=dates,columns=NEW)
    for i in range(22,len(dates)):
        date=dates[i];past=source.rv.to_numpy(float)[i-22:i]
        if ticker=='IRAO' and BAD in dates[i-22:i+1]:continue
        med=np.median(past)
        if not np.isfinite(med) or med<=0:continue
        delta=np.sqrt(med/22)
        day=days.get(date)
        if day is None:continue
        price=longest(day)
        if len(price)<2:continue
        length,sign,overs,age=exits(price,delta)
        value=measures(length,sign,overs,len(price)-1,delta,abs(np.log(price[-1]/price[0])))
        out.loc[date]=[value[c] for c in NEW]
    return out

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    mass.EARLY_APPROVED=EARLY_APPROVED;mass.FINAL_APPROVED=FINAL_APPROVED
    raw=mass.read_raw(end);_,source=mass.prev.last.STATES[id(raw)]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    profiles={}
    for t,b in source.groupby('ticker',sort=False):
        path=mass.prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=mass.prev.audit.read(path,['timestamp','open','close'],end)
        digest=mass.prev.audit.sha(rows)
        assert len(rows)==refs.loc[t,'rows'] and digest==refs.loc[t,'sha256']
        profiles[t]=daily(rows,b,t)
        SOURCES.append(dict(end=end,ticker=t,rows=len(rows),sha256=digest))
    STATES[id(raw)]=profiles
    return raw

def enrich(raw,p):
    p=p.drop(columns=list(NEW),errors='ignore').copy();out=np.full((len(p),len(NEW)),np.nan)
    for t,ix in p.groupby('ticker').indices.items():
        tab=STATES[id(raw)][t];dates=pd.DatetimeIndex(p.date.iloc[ix]);u=tab.index.searchsorted(dates,side='left')-1
        valid=u>=0;assert (tab.index[u[valid]]<dates[valid]).all()
        out[ix[valid]]=tab.to_numpy()[u[valid]]
    return pd.concat([p,pd.DataFrame(out,columns=NEW,index=p.index)],axis=1)
def pairs(raw):return enrich(raw,mass.pairs(raw))
def attach(raw,q):return enrich(raw,mass.attach(raw,q))

def build(v,job,k):
    cols=list(WK[k])+[f'x{k}',f't{k}']
    use=v[np.isfinite(v[cols]).all(1)]
    job['available'][k]=len(use)
    if len(use)<22 or job['c']<=0:return None
    r=use.rv.to_numpy()/(use.B.to_numpy()*(job['c']+job['d']))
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
    assert np.isfinite(q).all() and np.isfinite(v).all()
    return np.sum(q*(1-v))+22*(d-t),22+np.sum((q*q)*v)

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
    if name=='V':return dict(beta=np.empty(0),live=False,prior=0.,err=0.,r=r)
    cols=list(range(src.shape[1]-2))+[-1 if name=='T' else -2]
    X,norm=mass.prev.design(src[:,cols]);W=X[:,:-1];x=X[:,-1]
    a,q,live,V=nuisance(W,x);d=0.;err=0.
    if live:
        # Independent monotone scalar root, rather than joint Newton updates.
        derivative=lambda d:np.sum(q*(1-r*np.exp(-d*q)))+22*d
        if derivative(-1)>=0:d=-1.
        elif derivative(1)<=0:d=1.
        else:
            lo,hi=-1.,1.
            for _ in range(75):
                mid=(lo+hi)/2
                if derivative(mid)>0:hi=mid
                else:lo=mid
            d=(lo+hi)/2
        gradient,curvature=slope(q,r,d,0.)
        err=abs(d-np.clip(d-gradient/curvature,-1,1));assert err<=1e-10
    return dict(param=norm,r=r,live=live,prior=0.,err=err,beta=np.r_[a,d],q=q,range=(q.min(),q.max()),V=V,Z=W,x=x)

def fit(p,cut):
    base=mass.prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);jobs={};counts={}
    for (h,t),v in z.groupby(['h','ticker']):
        counts[h,t]=len(v)
        job=mass.payload(v)
        if job is None:continue
        job.update(co={},available={},data={});jobs[h,t]=job
        for k in K:
            info=build(v,job,k);job['data'][k]=info
            if info is None:continue
            for name in 'PVT':
                job['co'][k,name]=estimate(info,k,name)
    for (h,t),job in jobs.items():
        for (k,name),c in job['co'].items():
            beta=c['beta'];err=c['err']
            rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=c['prior'],rank=len(c.get('V',())),live=c['live'],norm_r=np.linalg.norm(c['r']))
            rec.update({f'b{j}':beta[j] if j<len(beta) else np.nan for j in range(17)});COEF.append(rec)
    return base,jobs,counts

def shift(c,k,name,table):
    if name=='V':return np.zeros(len(table))
    cols=list(range(table.shape[1]-2))+[-1 if name=='T' else -2]
    X=mass.prev.design(table[:,cols],c['param'])[0]
    W=X[:,:-1];b=c['beta'];q=np.clip(X[:,-1]-ax(W,b[:-1]),*c['range'])
    g=q*b[-1];g[~supported(c['V'],W)]=0.
    assert np.isfinite(g).all()
    return g

def diagnostic(c):
    return c['beta'][-1] if c['live'] else 0.
def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=mass.prev.earlier.controls(q,legacy)[1]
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
            print('EARLY571',branch,block,flush=True)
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
def forecasts(period,h,n=571):
    assert FINAL_APPROVED and n==571
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H571_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready571']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_571.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H571_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_571.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H571_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready571.to_numpy()
                wait(DATA/f'krug_571/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_571/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent571',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_571.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_571.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_571.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_571/CHANNELS.csv')
    previous.metrics.old.RULES[571]=rules
    previous.metrics.audit(571,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[571]=rules;previous.core.binding.retained_baseline(571);previous.metrics.old.rmse_comparison(571)
    for rule in rules:previous.metrics.old.benchmark_tables(571,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_571/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_571.csv',index=False)
    print('PASS independent571 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
