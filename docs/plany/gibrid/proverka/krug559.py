"""К562. Независимая сверка непосредственно по A558."""
import argparse, math
from math import fsum
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor,cho_solve
import krug558 as last
from krug558 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,audit,START,earlier
OUT=ROOT/'proverka/early_559'
EARLY_APPROVED=False
FINAL_APPROVED=False
BASE='H152_P22'
COEF=[];SOURCES=[];NUMERICAL=[];STATES={}
W=('logB','logY','event','share','recent','freq')
WK={5:W+('N','O'),22:W+('switches',),63:W+('m','low','u','v','uv','covneg')}
COLS=tuple(dict.fromkeys([s for k in K for s in WK[k]]+['x5','x22','x63','duration']))
KEYS=[(k,t) for k in K for t in (['P','T','V','L'] if k==22 else ['P','T','V'])]
def fields(k,which):
    if which=='V':return WK[k]
    return WK[k]+(('duration' if which=='L' else f'x{k}'),)

def bar_summary(bars):
    assert bars.timestamp.is_monotonic_increasing and bars.timestamp.is_unique
    close=bars.close.to_numpy()
    assert np.min(close)>0 and np.isfinite(close).all()
    day=bars.timestamp.dt.normalize()
    ix=pd.factorize(day,sort=False)[0]
    r=np.r_[0.,np.log(close[1:]/close[:-1])]
    same=ix[1:]==ix[:-1]
    pair=np.abs(r[1:]*r[:-1])*same*np.pi/4
    b=r*r-np.r_[0.,pair]-np.r_[pair,0.]
    pos=np.maximum(b,0.)
    def total(x):return np.bincount(ix,weights=x)
    def ratio(a,d):return np.divide(a,d,out=np.zeros_like(d),where=d>0)
    y=total(r*r)
    bv=total(np.r_[0.,2*pair])
    excess=total(b)
    np.testing.assert_allclose(excess,y-bv,atol=1.e-14,rtol=1.e-10)
    opening=r[np.r_[True,~same]]
    S=ratio(total(-np.sign(r)*pos),total(pos))
    N=ratio(total(-np.sign(r)*r*r),y)
    O=ratio(-np.sign(opening)*opening*opening,y)
    return pd.DataFrame(dict(y=y,bv=bv,j=np.maximum(0,y-bv),S=S,N=N,O=O),index=pd.DatetimeIndex(day.unique()))

def personal(windows):
    a=windows[:,-1]
    same=windows==a[:,None]
    count=same.sum(1)
    length=np.cumprod(same[:,::-1],axis=1).sum(1)
    sign=2*a-1
    return dict(event=a,recent=windows[:,-5:].mean(1),freq=windows.mean(1),
                switches=np.count_nonzero(np.diff(windows),axis=1),
                duration=sign*length/22,x22=sign*(length-22./(23-count))/22)

def turnover(rows,masks,event):
    e=rows[:-1];d=rows[1:]
    valid=masks[:-1]&masks[1:]
    n=valid.sum(1)
    def avg(a):return np.divide(np.where(valid,a,0.).sum(1),n,out=np.zeros(len(n)),where=n>=2)
    u=avg(e);v=avg(d)
    den=n*n
    num=np.where(valid,e,0).sum(1)*np.where(valid,d,0).sum(1)-n*np.where(valid,e*d,0).sum(1)
    T=np.divide(num,den,out=np.zeros(len(n)),where=n>=2)
    return dict(m=n/16,low=(n<2).astype(float),u=u,v=v,uv=u*v,covneg=T,x63=(1-event)*T)

def profile(source,daily):
    s=source.sort_values(['ticker','date']).copy()
    s['hit']=s.jump.gt(0).astype(float)
    s.loc[s.ticker.eq('IRAO')&s.date.eq(BAD),'hit']=np.nan
    common=s.pivot(index='date',columns='ticker',values='hit')
    result={}
    for t,b in s.groupby('ticker'):
        dt=pd.DatetimeIndex(b.date)
        dv=daily[t].loc[dt]
        assert dt.is_unique
        event=b.hit.to_numpy()
        info=pd.DataFrame(index=dt,columns=COLS,dtype=float)
        if len(dt)>=22:
            win=np.lib.stride_tricks.sliding_window_view(event,22)
            for col,data in personal(win).items():info.loc[dt[21:],col]=data
        peers=common.drop(columns=t).loc[dt].to_numpy()
        flow=turnover(peers,np.isfinite(peers),event[1:])
        for col,data in flow.items():info.loc[dt[1:],col]=data
        y=b.rv.to_numpy()
        info['N']=dv.N;info['O']=dv.O
        info['share']=np.divide(b.jump.to_numpy(),y,out=np.zeros(len(y)),where=y>0)
        info['x5']=info.share*dv.S
        info['logY']=y
        result[t]=info
    return result

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    last.EARLY_APPROVED=EARLY_APPROVED;last.FINAL_APPROVED=FINAL_APPROVED
    raw=last.read_raw(end)
    _,source=last.STATES[id(raw)]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query("end==@end").set_index('ticker')
    daily={}
    for t,b in source.groupby('ticker'):
        file=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=audit.read(file,['timestamp','open','close'],end)
        known=refs.loc[t]
        sha=audit.sha(rows)
        assert len(rows)==known.rows and sha==known.sha256
        daily[t]=bar_summary(rows)
        assert list(daily[t].index)==list(b.date)
        for field,column in [('rv','y'),('bv','bv'),('jump','j')]:
            np.testing.assert_allclose(daily[t][column],b[field],rtol=1e-10,atol=1e-14)
        np.testing.assert_array_equal(daily[t].j.gt(0).to_numpy(),b.jump.gt(0).to_numpy())
        SOURCES.append(dict(end=end,ticker=t,source_sha=known.source_sha,rows=len(rows),sha256=sha))
    STATES[id(raw)]=profile(source,daily)
    return raw

def append(raw,q):
    data=np.full((len(q),len(COLS)),np.nan)
    for t,ix in q.groupby('ticker').indices.items():
        sub=STATES[id(raw)][t]
        dates=pd.DatetimeIndex(q.date.iloc[ix])
        pos=sub.index.searchsorted(dates,side='left')-1
        good=(pos>=21)&q.B.iloc[ix].gt(0).to_numpy()
        ids=ix[good]
        part=sub.iloc[pos[good]].copy()
        assert (part.index<dates[good]).all()
        B=q.B.to_numpy()[ids]
        part['logB']=np.log(B)
        part['logY']=np.log(part.logY.to_numpy()/B)
        assert np.isfinite(part.to_numpy()).all()
        data[ids]=part.to_numpy()
    return pd.concat([q,pd.DataFrame(data,columns=COLS,index=q.index)],axis=1)

def pairs(raw):
    _,source=last.STATES[id(raw)]
    p=earlier.old.pairs(raw)
    target=source[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'})
    return append(raw,p.merge(target,on=['ticker','tp'],how='left',validate='many_to_one'))

def attach(raw,query):
    return append(raw,earlier.old.attach(raw,query))

def design(x,par=None):
    if par is None:
        live=np.ptp(x,axis=0)>0
        mu=x.mean(axis=0)
        sd=x.std(axis=0)
        assert (sd[live]>0).all()
        center=None
    else:live,mu,sd,center=par
    out=np.zeros_like(x)
    out[:,live]=np.tanh((x[:,live]-mu[live])/sd[live])
    if center is None:center=out.mean(axis=0)
    return out-center,(live,mu,sd,center)

def solve(x,y):
    Z,p=design(x)
    M=np.einsum('ij,ik->jk',Z,Z)+22*np.eye(Z.shape[1])
    rhs=np.einsum('ij,i->j',Z,y)
    beta=cho_solve(cho_factor(M),rhs)
    beta[~p[0]]=0.
    residual=np.max(abs(M@beta-rhs))
    assert residual<=1e-9*max(1.,np.max(abs(rhs)))
    return p,beta,residual

def train(z,context):
    n=len(z)
    if n<22:
        for k,m in KEYS:COEF.append(dict(**context,k=k,model=m,n=n,active=False))
        return None
    C=((z.rv-z.target_jump)/z.B).to_numpy()
    D=(z.target_jump/z.B).to_numpy()
    R=C+D
    f=fsum(C)/fsum(R) if fsum(R)>0 else .5
    c=(fsum(C)+22*f)/(n+22)
    d=(fsum(D)+22*(1-f))/(n+22)
    hits=z.target_jump.gt(0.).to_numpy()
    q=(hits.sum()+1)/(n+2)
    active=bool(0<hits.sum()<n and c>0)
    co={}
    for k,m in KEYS:
        rec=dict(**context,k=k,model=m,n=n,c=c,d=d,q=q,active=active)
        if active:
            cols=list(fields(k,m));x=z[cols].to_numpy()
            y=R-(c+d) if m=='T' else hits-q
            p,beta,err=solve(x,y)
            co[k,m]=(p,beta)
            rec.update(dict(residual=err,**{f'b{j}':v for j,v in enumerate(beta)}))
        COEF.append(rec)
    return c,d,q,co

def fit(p,cut):
    base=earlier.legacy_fit(p,cut)
    eligible=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[eligible].sort_values(['h','ticker','date'])
    assert z.tp.lt(cut).all() and z.date.lt(z.tp).all() and not z.duplicated(['h','ticker','date']).any()
    active={};counts={};grouped=z.groupby(['h','ticker']).indices
    for h in H:
        for t in sorted(TICKERS):
            ids=grouped.get((h,t),[]);counts[h,t]=len(ids)
            job=train(z.iloc[ids],dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t))
            if job is not None:active[h,t]=job
    return base,active,counts

def decide(z,model):
    legacy,active,counts=model;D0=earlier.controls(z,legacy)[1]
    result=np.repeat(D0[:,None],11,axis=1)
    available=np.zeros(len(z),bool)
    stats=np.full((len(z),10),np.nan)
    for key,ids in z.groupby(['h','ticker']).indices.items():
        if key not in active:continue
        use=ids[z.B.to_numpy()[ids]>0]
        if not len(use):continue
        c,d,q,co=active[key]
        B=z.B.to_numpy()[use]
        result[use,:]=B[:,None]*(c+d)
        stats[use,0]=q
        if not co:
            stats[use,1:7]=q
            stats[use,7:]=0.
            continue
        for (k,m),(param,beta) in co.items():
            Z=design(z[list(fields(k,m))].to_numpy()[use],param)[0]
            slope=np.einsum('ij,j->i',Z,beta)
            j=K.index(k)
            if m=='T':
                result[use,4+j]=B*np.maximum(.01*(c+d),c+d+slope)
                continue
            raw=q+slope
            p=np.clip(raw,0.,1.)
            col=1+j if m=='P' else 7+j if m=='V' else 10
            result[use,col]=B*(c+d*p/q)
            if m=='P':stats[use,1+j]=p;stats[use,7+j]=raw
            if m=='V':stats[use,4+j]=p
        available[use]=True
    assert np.isfinite(result[available]).all() and (result[available]>0).all()
    return result[:,1:4],D0,result[:,0],result[:,4:7],result[:,7:10],available,result[:,10],stats

def probability(z,pred,branch,h,prob,bins):
    x,_,I,_,_,ok,_,stats=pred
    hit=z.target_jump.gt(0).to_numpy()
    y=z.rv.to_numpy()
    D=(z.target_jump/z.B).to_numpy()
    R=y/z.B.to_numpy()
    for j,k in enumerate(K):
        q,p,v,r=stats[:,0],stats[:,1+j],stats[:,4+j],stats[:,7+j]
        for t in TICKERS:
            own=z.ticker.eq(t).to_numpy()
            eligible=own&ok
            raised=eligible&(p>q)
            false=raised&~hit
            good=false&(y>0)
            a=eligible&hit
            record=dict(branch=branch,h=h,k=k,ticker=t,n=eligible.sum(),inactive=(own&~ok).sum(),hits=a.sum())
            if eligible.any():
                def avg(w):return w[eligible].mean()
                record.update(p=avg(p),q=avg(q),brier_p=avg((p-hit)**2),brier_q=avg((q-hit)**2),brier_v=avg((v-hit)**2),
                              clipped=(eligible&((r<0)|(r>1))).sum(),raised=raised.sum(),false=false.sum(),false_n=good.sum(),
                              false_loss=fsum(loss(y[good],x[good,j])-loss(y[good],I[good])),
                              severity=D[a].mean() if a.any() else np.nan,share=fsum(D[eligible])/fsum(R[eligible]) if R[eligible].sum()>0 else np.nan)
            prob.append(record)
        b=np.searchsorted([.2,.4,.6,.8],p,side='right')
        for u in range(5):
            keep=ok&(b==u)
            bins.append(dict(branch=branch,h=h,k=k,bin=u,n=keep.sum(),sum_p=fsum(p[keep]),hits=hit[keep].sum()))

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];prob=[];bins=[];length=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=z[z.h.eq(h)]
                q=allq[allq.rv.gt(0)]
                x,D,I,T,v,ok,L,stats=decide(q,model)
                rates=np.column_stack([q.B,D,I,x,T,v,L])
                scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[j+3],delta=scores[j+3]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[j+6],unbounded=scores[j+9]))
                length.append(dict(branch=branch,block=block,h=h,k=22,loss=scores[12]))
                if block==str(year):
                    probability(allq,decide(allq,model),branch,h,prob,bins)
                    for j,rule in zip(range(1,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    for t in TICKERS:
                        available=q.ticker.eq(t).to_numpy()&ok;n=model[2][h,t]
                        for j,k in enumerate(K):
                            changed=(abs(np.log(x[available,j]/I[available]))>1e-12).sum()
                            diagnostics.append(dict(branch=branch,h=h,ticker=t,k=k,n=n,available=int(available.sum()),changed=changed))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('sources',SOURCES),('coef',COEF),('inputs',INPUTS),('probability',prob),('bins',bins),('run',length)]:
        pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)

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
        V,_,_,_,_,effective,_,_=decide(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=559):
    assert FINAL_APPROVED and n==559
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H559_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_559/{name}_{period}_h{h}.parquet')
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
        pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_559.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_559.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_559.csv',index=False)
        raise ValueError('independent pass exceeds threshold')
    previous.metrics.old.RULES[559]=rules
    previous.metrics.audit(559,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[559]=rules;previous.core.binding.retained_baseline(559);previous.metrics.old.rmse_comparison(559)
    for rule in rules:previous.metrics.old.benchmark_tables(559,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_559/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    raw=pd.DataFrame(NUMERICAL)
    raw.to_csv(ROOT/'proverka/NUMERICS_RAW_559.csv',index=False)
    ordered=raw.drop_duplicates()
    assert len(ordered)==27 and not ordered.duplicated(['period','h','k']).any()
    assert ordered.n.sum()==752043 and not FAIL
    ordered.to_csv(ROOT/'proverka/NUMERICS_559.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_559.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_559.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_559.csv',index=False)
    print('559 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument("--verify",action="store_true");args=parser.parse_args();VERIFY=args.verify
    EARLY_APPROVED=not args.final_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
