"""Independent K563 implementation; author code is never imported. Data gates closed."""
import argparse
from math import fsum
import numpy as np
import pandas as pd
import krug559 as prev
from krug559 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition,load,control,compact519

EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_560'
W=('logB','logY','event','share','recent','freq')
WK={5:W+('blocks','block_f','block_a'),22:W+('first','concentration'),63:W}
COLS=tuple(dict.fromkeys([c for k in K for c in WK[k]]+['x5','x22']))
STATES={};COEF=[];SOURCES=[]


def blocks(events,shares):
    e=np.asarray(events,float).reshape(-1,4,5)
    f=np.asarray(shares,float).reshape(-1,4,5)
    counts=e.sum(2);nonempty=counts>0;m=nonempty.sum(1)
    freq=counts/5
    severity=np.divide((e*f).sum(2),counts,out=np.zeros_like(counts),where=nonempty)
    def avg(a):return np.divide(np.where(nonempty,a,0).sum(1),m,out=np.zeros(len(m)),where=m>0)
    af,aa=avg(freq),avg(severity)
    covariance=avg(freq*severity)-af*aa
    covariance[m<2]=0.
    return dict(blocks=m/4,block_f=af,block_a=aa,x5=covariance)


def bar_features(bars):
    assert bars.timestamp.is_monotonic_increasing and bars.timestamp.is_unique
    close=bars.close.to_numpy();assert (close>0).all() and np.isfinite(close).all()
    days=bars.timestamp.dt.normalize();ix=pd.factorize(days,sort=False)[0]
    r=np.r_[0.,np.log(close[1:]/close[:-1])];same=ix[1:]==ix[:-1]
    left=np.r_[0.,np.where(same,abs(r[:-1]),0.)]
    right=np.r_[np.where(same,abs(r[1:]),0.),0.]
    energy=np.maximum(0.,r*r-np.pi/4*abs(r)*(left+right))
    total=lambda a:np.bincount(ix,weights=a)
    y=total(r*r);bv=total(np.pi/2*abs(r)*left);excess=np.maximum(y-bv,0.)
    ratio=lambda a,b:np.divide(a,b,out=np.zeros_like(b),where=b>0)
    opening=r[np.r_[True,~same]]
    x=ratio(total(energy*energy),total(energy)**2);x[excess<=0]=0.
    squares=r*r
    return pd.DataFrame(dict(y=y,bv=bv,j=excess,first=ratio(opening**2,y),
                             concentration=ratio(total(squares*squares),y*y),x22=x),
                        index=pd.DatetimeIndex(days.unique()))


def profile(source,daily):
    result={}
    for t,b in source.sort_values(['ticker','date']).groupby('ticker'):
        dates=pd.DatetimeIndex(b.date);dv=daily[t].loc[dates]
        e=b.jump.gt(0).to_numpy(float);y=b.rv.to_numpy()
        share=np.divide(b.jump.to_numpy(),y,out=np.zeros_like(y),where=y>0)
        e[(t=='IRAO')&(dates==BAD)]=np.nan
        info=pd.DataFrame(index=dates,columns=COLS,dtype=float)
        if len(dates)>=22:
            ew=np.lib.stride_tricks.sliding_window_view(e,22)
            fw=np.lib.stride_tricks.sliding_window_view(share,22)
            info.loc[dates[21:],'event']=ew[:,-1]
            info.loc[dates[21:],'recent']=ew[:,-5:].mean(1)
            info.loc[dates[21:],'freq']=ew.mean(1)
            for col,data in blocks(ew[:,-20:],fw[:,-20:]).items():info.loc[dates[21:],col]=data
            # A broken 22-day window invalidates every new feature, never renumbers dates.
            good=np.isfinite(ew).all(1)
            for col in ['first','concentration','x22']:
                info.loc[dates[21:],col]=np.where(good,dv[col].to_numpy()[21:],np.nan)
        info['share']=share;info['logY']=y
        result[t]=info
    return result


def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    prev.EARLY_APPROVED=EARLY_APPROVED;prev.FINAL_APPROVED=FINAL_APPROVED
    raw=prev.read_raw(end);_,source=prev.last.STATES[id(raw)]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker')
    daily={}
    for t,b in source.groupby('ticker'):
        path=prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=prev.audit.read(path,['timestamp','open','close'],end)
        known=refs.loc[t];sha=prev.audit.sha(rows)
        assert len(rows)==known.rows and sha==known.sha256
        daily[t]=bar_features(rows)
        assert list(daily[t].index)==list(b.date)
        for a,c in [('rv','y'),('bv','bv'),('jump','j')]:np.testing.assert_allclose(daily[t][c],b[a],rtol=1e-10,atol=1e-14)
        np.testing.assert_array_equal(daily[t].j.gt(0),b.jump.gt(0))
        SOURCES.append(dict(end=end,ticker=t,rows=len(rows),sha256=sha))
    STATES[id(raw)]=profile(source,daily)
    return raw


def append(raw,q):
    data=np.full((len(q),len(COLS)),np.nan)
    for t,ix in q.groupby('ticker').indices.items():
        p=STATES[id(raw)][t];dates=pd.DatetimeIndex(q.date.iloc[ix]);pos=p.index.searchsorted(dates,side='left')-1
        good=(pos>=21)&q.B.iloc[ix].gt(0).to_numpy();ids=ix[good]
        part=p.iloc[pos[good]].copy();assert (part.index<dates[good]).all()
        B=q.B.to_numpy()[ids];part.logB=np.log(B);part.logY=np.log(part.logY.to_numpy()/B)
        data[ids]=part.to_numpy()
    return pd.concat([q,pd.DataFrame(data,columns=COLS,index=q.index)],axis=1)


def pairs(raw):
    _,s=prev.last.STATES[id(raw)]
    p=prev.earlier.old.pairs(raw)
    target=s[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'})
    return append(raw,p.merge(target,on=['ticker','tp'],how='left',validate='many_to_one'))


def attach(raw,q):return append(raw,prev.earlier.old.attach(raw,q))


def regression(x,y,prior=0.):
    Z,p=prev.design(x)
    rhs=np.einsum('ij,i->j',Z,y);center=np.zeros(Z.shape[1]);center[-1]=prior
    if not p[0][-1]:center[-1]=0.
    augmented=np.vstack([Z,np.sqrt(22)*np.eye(Z.shape[1])])
    target=np.r_[y,np.sqrt(22)*center]
    beta=np.linalg.lstsq(augmented,target,rcond=None)[0];beta[~p[0]]=0.
    M=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1])
    fullrhs=rhs+22*center;error=np.max(abs(np.einsum('ij,j->i',M,beta)-fullrhs))
    assert error<=1e-9*max(1.,np.max(abs(fullrhs)))
    return p,beta,error


def payload(z):
    n=len(z)
    if n<22:return None
    D=(z.target_jump/z.B).to_numpy();C=((z.rv-z.target_jump)/z.B).to_numpy();R=C+D
    fraction=fsum(C)/fsum(R) if fsum(R)>0 else .5
    c=(fsum(C)+22*fraction)/(n+22);d=(fsum(D)+22*(1-fraction))/(n+22)
    positive=D>0;q=(positive.sum()+1)/(n+2)
    active=bool(positive.sum()>=22 and positive.sum()<n and c>0)
    return dict(n=n,c=c,d=d,q=q,a0=d/q,active=active,D=D,positive=positive,z=z)


def donor_prior(jobs,key):
    own=jobs[key]
    if not own['live_last']:return 0.
    donors=[v for (h,t),v in jobs.items() if h==key[0] and t!=key[1] and v['active']]
    return fsum(v['G'] for v in donors)/(22+fsum(v['H'] for v in donors))


def train(p,cut):
    base=prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);assert z.tp.lt(cut).all() and z.date.lt(z.tp).all()
    jobs={};counts={}
    for h in H:
        for t in sorted(TICKERS):
            v=z[z.h.eq(h)&z.ticker.eq(t)];counts[h,t]=len(v);job=payload(v)
            if job is None:continue
            jobs[h,t]=job
            if job['active']:
                x=v.loc[job['positive'],list(WK[22])+['x22']].to_numpy();Z,param=prev.design(x)
                job.update(live_last=bool(param[0][-1]),H=fsum(Z[:,-1]**2),G=fsum(Z[:,-1]*(job['D'][job['positive']]-job['a0'])))
    for key,job in jobs.items():
        co={};v=job['z'];D=job['D'];hit=job['positive'];a0=job['a0']
        if job['active']:
            for k in K:
                full=list(WK[k])+([f'x{k}'] if k!=63 else [])
                co[k,'T']=regression(v[full].to_numpy(),D-job['d'])
                if k in [5,22]:
                    co[k,'V']=regression(v.loc[hit,list(WK[k])].to_numpy(),D[hit]-a0)
                    co[k,'P']=regression(v.loc[hit,full].to_numpy(),D[hit]-a0,donor_prior(jobs,key) if k==22 else 0.)
                    if k==22:co[k,'U']=regression(v.loc[hit,full].to_numpy(),D[hit]-a0)
                else:
                    positive=D[hit];A=fsum(positive)/len(positive);M=fsum(np.minimum(positive,1))/len(positive)
                    tail=positive>1;r=tail.mean();L=fsum(positive[tail]-1)/tail.sum() if tail.any() else 0.
                    job.update(A=A,M=M,r=r,L=L)
                    co[k,'m']=regression(v.loc[hit,list(W)].to_numpy(),np.minimum(positive,1)-M)
                    co[k,'r']=regression(v.loc[hit,list(W)].to_numpy(),tail.astype(float)-r)
                    co[k,'U']=regression(v.loc[hit,list(W)].to_numpy(),positive-a0)
        job['co']=co
        for (k,name),(param,beta,err) in co.items():
            positive=job['D'][job['positive']];tail=positive[positive>1]-1
            rec=dict(cut=str(pd.Timestamp(cut).date()),h=key[0],ticker=key[1],k=k,model={'m':'M','r':'R'}.get(name,name),n=job['n'],positive=int(job['positive'].sum()),c=job['c'],d=job['d'],q=job['q'],a0=job['a0'],active=job['active'],residual=err)
            rec.update({f'b{j}':v for j,v in enumerate(beta)})
            COEF.append(rec)
    return base,jobs,counts


fit=train

def predict(q,model,details=False):
    legacy,jobs,counts=model;D0=prev.earlier.controls(q,legacy)[1]
    P=np.repeat(D0[:,None],3,1);T=P.copy();V=P.copy();U=P.copy();I0=D0.copy();ok=np.zeros(len(q),bool)
    sizes=np.full((len(q),3),np.nan);controls=sizes.copy();tail_probability=np.full(len(q),np.nan)
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in jobs:continue
        ids=ids[q.B.to_numpy()[ids]>0];job=jobs[key];B=q.B.to_numpy()[ids];c,d,a0,prob=job['c'],job['d'],job['a0'],job['q']
        I0[ids]=B*(c+d);P[ids]=T[ids]=V[ids]=U[ids]=I0[ids,None]
        if not job['active']:continue
        def correction(k,name,columns):
            param,beta,_=job['co'][k,name];Z=prev.design(q[columns].to_numpy()[ids],param)[0]
            return np.einsum('ij,j->i',Z,beta)
        for j,k in enumerate(K):
            full=list(WK[k])+([f'x{k}'] if k!=63 else [])
            T[ids,j]=B*(c+np.maximum(.01*d,d+correction(k,'T',full)))
            if k in [5,22]:
                a=np.maximum(.01*a0,a0+correction(k,'P',full));av=np.maximum(.01*a0,a0+correction(k,'V',list(WK[k])))
                au=np.maximum(.01*a0,a0+correction(k,'U',full)) if k==22 else av
            else:
                m=np.clip(job['M']+correction(k,'m',list(W)),0,1);r=np.clip(job['r']+correction(k,'r',list(W)),0,1)
                a=np.maximum(.01*a0,(m+r*job['L'])*a0/job['A'])
                av=np.maximum(.01*a0,(m+job['r']*job['L'])*a0/job['A'])
                au=np.maximum(.01*a0,a0+correction(k,'U',list(W)))
            P[ids,j]=B*(c+prob*a);V[ids,j]=B*(c+prob*av);U[ids,j]=B*(c+prob*au)
            sizes[ids,j]=a;controls[ids,j]=av
            if k==63:tail_probability[ids]=r
        ok[ids]=True
    assert np.isfinite(P[ok]).all() and (P[ok]>0).all()
    result=(P,D0,I0,T,V,ok,U)
    return result+(dict(a=sizes,v=controls,r=tail_probability),) if details else result





def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];extra=[];parts=[];diagnostics=[];conditional=[];severity=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            query=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=query[query.h.eq(h)];q=allq[allq.rv.gt(0)]
                X,D0,I0,T,V,ok,U=predict(q,model)
                rates=np.column_stack([q.B,D0,I0,X,T,V,U])
                scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[3+j],delta=scores[3+j]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[6+j],unbounded=scores[9+j]))
                    if k!=5:extra.append(dict(branch=branch,block=block,h=h,k=k,loss=scores[12+j]))
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    fullpred=predict(allq,model,True)
                    AX,AD,AI,AT,AV,Aok,AU,detail=fullpred
                    for t in TICKERS:
                        own=allq.ticker.eq(t).to_numpy();job=model[1].get((h,t));active=own&Aok
                        for j,k in enumerate(K):
                            rec=dict(branch=branch,h=h,ticker=t,k=k,n=model[2][h,t],available=int(active.sum()),changed=int((active&(abs(np.log(AX[:,j]/AI))>1e-12)).sum()))
                            if job is not None:rec.update(positive=int(job['positive'].sum()),tail=int((job['D'][job['positive']]>1).sum()),c=job['c'],d=job['d'],q=job['q'],a0=job['a0'])
                            diagnostics.append(rec)
                            event=active&allq.target_jump.gt(0).to_numpy()
                            if event.any():
                                size=(allq.target_jump/allq.B).to_numpy()[event]
                                a=detail['a'][event,j];av=detail['v'][event,j]
                                conditional.append(dict(branch=branch,h=h,ticker=t,k=k,n=int(event.sum()),P=loss(size,a).mean(),V=loss(size,av).mean(),a0=loss(size,np.full(len(size),job['a0'])).mean()))
                            sr=dict(branch=branch,h=h,ticker=t,k=k,n=int(active.sum()),inactive=int((own&~Aok).sum()),hits=int(event.sum()),tail=int((allq.target_jump.gt(allq.B).to_numpy()&event).sum()))
                            if active.any():
                                false=active&(detail['a'][:,j]>job['a0'])&~allq.target_jump.gt(0).to_numpy()
                                good=false&allq.rv.gt(0).to_numpy()
                                sr.update(false=int(false.sum()),false_n=int(good.sum()),false_loss=fsum(loss(allq.rv.to_numpy()[good],AX[good,j])-loss(allq.rv.to_numpy()[good],AI[good])))
                            if event.any():
                                sr.update(size_p=loss(size,a).mean(),size_v=loss(size,av).mean(),size0=loss(size,np.full(len(size),job['a0'])).mean())
                                if k==63:
                                    actual=(size>1).astype(float);pr=detail['r'][event]
                                    sr.update(brier=np.mean((pr-actual)**2),brier0=np.mean((job['r']-actual)**2))
                            severity.append(sr)
            print('EARLY560',branch,block,flush=True)
    pd.DataFrame([dict(branch=r['branch'],block=r['block'],h=r['h'],k=r['k'],loss=r['unbounded']) for r in rows]).to_csv(OUT/'unbounded.csv',index=False)
    for name,value in [('validation',rows),('extra',extra),('decomposition',parts),('diagnostics',diagnostics),('conditional',conditional),('severity',severity),('coef',COEF),('sources',SOURCES)]:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)



from functools import lru_cache
INPUTS=prev.INPUTS;CLOCK_SOURCES=prev.CLOCK_SOURCES;COMPONENT_SOURCES=prev.COMPONENT_SOURCES
REPLAY=False;FAIL=[];COVER=[]
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED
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
        V,_,_,_,_,effective,_=predict(q.iloc[idx],registered_model(period,cutoff))
        if not REPLAY:
            for i in idx[effective]:
                COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cutoff))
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
def forecasts(period,h,n=560):
    assert FINAL_APPROVED and n==560
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H560_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_560/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            delta=abs(p[col].to_numpy()-saved[col].to_numpy())
            assert np.isfinite(delta).all()
            lim=1e-14+1e-12*abs(saved[col].to_numpy())
            for row in np.flatnonzero(delta>lim):
                FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED,'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')

    for period in ('full','T2019','extended'):
        for hh in H:
            forecasts(period,hh)
            print('independent',period,hh,len(FAIL),'excesses',flush=True)
    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:
        pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_560.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_560.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_560.csv',index=False)
        raise ValueError('independent pass exceeds threshold')
    previous.metrics.old.RULES[560]=rules
    previous.metrics.audit(560,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[560]=rules;previous.core.binding.retained_baseline(560);previous.metrics.old.rmse_comparison(560)
    for rule in rules:previous.metrics.old.benchmark_tables(560,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_560/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    raw=pd.DataFrame(NUMERICAL)
    raw.to_csv(ROOT/'proverka/NUMERICS_RAW_560.csv',index=False)
    ordered=raw.drop_duplicates()
    assert len(ordered)==27 and not ordered.duplicated(['period','h','k']).any()
    assert ordered.n.sum()==752043 and not FAIL
    ordered.to_csv(ROOT/'proverka/NUMERICS_560.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_560.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_560.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_560.csv',index=False)
    print('560 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument("--verify",action="store_true");args=parser.parse_args();VERIFY=args.verify
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    assert EARLY_APPROVED != FINAL_APPROVED, 'Choose exactly one explicit approved gate'
    if FINAL_APPROVED:audit_final()
    else:early()
