"""K571. Independent three-state predictor with private clocks and masked donor sets."""
from math import fsum
from functools import lru_cache
import argparse
import hashlib
import subprocess
import numpy as np
import pandas as pd
import krug559 as old
from krug559 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,audit,START,earlier
OUT=ROOT/'proverka/early_568'
BASE='H152_P22'
EARLY_APPROVED=False
FINAL_APPROVED=False
SOURCES=[];STATES={};COEF=[];COVER=[];NUMERICAL=[];FAIL=[]

def guard():
    assert __debug__ and ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K571_krug568.md').read_bytes()).hexdigest()=='70a2c2f9d8617acc36836f9fffecc5b899808dbd45036115eaf6234620cb578d'

def axes(src):
    # Strictly same-day breadth, without self. Each instrument keeps its own calendar.
    flag=src.jump.gt(0).astype(float).mask(src.jump.isna()|(src.ticker.eq("IRAO")&src.date.eq(BAD)))
    count=flag.groupby(src.date).transform("count")-flag.notna().astype(int)
    total=flag.groupby(src.date).transform("sum")-flag
    share=(total/count.where(count>=2))
    ans={}
    for t,ids in src.groupby('ticker').indices.items():
        axis=pd.DatetimeIndex(src.date.iloc[ids])
        assert axis.is_monotonic_increasing and axis.is_unique
        event=flag.iloc[ids].to_numpy()
        m=share.iloc[ids].to_numpy()
        states=np.full(len(axis),-1,int)
        ii=np.flatnonzero((event[1:]==1)&np.isfinite(event[:-1])&np.isfinite(m[:-1])&np.isfinite(m[1:]))+1
        states[ii]=2*event[ii-1]+(m[ii]>m[ii-1])
        ans[t]=(axis,event,m,states)
    return ans

def label(values,h):
    values=np.asarray(values)
    L=h+1
    assert len(values)==L
    if not np.isfinite(values).all():return -1,-1
    empty=np.flatnonzero(values==0)
    if not len(empty):return L+1,0
    return int(empty[0])+1,1 if values[-1] else 2

def assign(state,q,labels=False):
    b=np.full(len(q),-1,int)
    first=b.copy();kind=b.copy()
    for t,ids in q.groupby('ticker').indices.items():
        axis,events,m,states=state[t]
        dates=q.date.iloc[ids]
        loc=axis.searchsorted(dates,side='left')
        available=loc>0
        b[ids[available]]=states[loc[available]-1]
        if labels:
            for n,i in zip(loc,ids):
                if pd.isna(q.tp.iat[i]):continue
                h=int(q.h.iat[i])
                assert axis[n]==q.date.iat[i] and axis[n+h]==q.tp.iat[i]
                first[i],kind[i]=label(events[n:n+h+1],h)
    return q.assign(b=b,exit_time=first,kind=kind)

def mature(p,cut):
    return p.loc[p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]

def moment(v):
    c=(v.rv-v.target_jump).to_numpy()/v.B.to_numpy()
    d=v.target_jump.to_numpy()/v.B.to_numpy()
    s=fsum(c+d)
    w=fsum(c)/s if s>0 else .5
    return (fsum(c)+22*w)/(len(v)+22)+(fsum(d)+22*(1-w))/(len(v)+22)

def pool(v):
    return (v.kind.to_numpy(),v.exit_time.to_numpy(),v.r.to_numpy())

def U(a,x):
    return (fsum(a)+22*x)/(len(a)+22)

def params(own,donors,h):
    L=h+1
    def prior(what,base,cond=lambda c,j:c>=0):
        q=base
        for c,j,r in (pool(donors),pool(own)):
            q=U(what(c,j,r)[cond(c,j)],q)
        return q
    def single(i):return lambda c,j:c==i
    def at(jj):return lambda c,j:j==jj
    def act(c,j):return c<2
    def size(c,j,r):return r
    def one(c,j,r):return c<2
    pi0=np.array([prior(lambda c,j,r:j==l,1/(L+1)) for l in range(1,L+2)])
    ac=np.array([prior(one,.5,at(l)) for l in range(1,L)])
    ac0=prior(one,.5,lambda c,j:j<L)
    mu=np.array([prior(size,1.,single(c)) for c in range(3)])
    muA=prior(size,1.,act)
    mean=prior(size,1.)
    prob=prior(one,.5)
    split=prior(lambda c,j,r:c==0,.5,act)
    assert abs(sum(pi0)-1)<1e-12
    cells={}
    for b in range(4):
        c,j,r=pool(own[own.b.eq(b)])
        p=U(c<2,prob)
        frac=U(c[c<2]==0,split)
        pi=(np.bincount(j,minlength=L+2)[1:]+22*pi0)/(len(j)+22)
        p5=np.array([p*frac,p*(1-frac),1-p])
        t5=np.array([p*split,p*(1-split),1-p])
        a=fsum(pi[:-2]*ac)
        a0=fsum(pi[:-2])*ac0
        p22=np.array([pi[-1],a,1-pi[-1]-a])
        t22=np.array([pi[-1],a0,1-pi[-1]-a0])
        if h==1:np.testing.assert_array_equal(p22,t22)
        scales=np.array([U(r[c==i],mu[i]) for i in range(3)])
        merged=U(r[c<2],muA)
        direct=U(r,mean)
        for k,z,t,x,y in [(5,p5,t5,p5@mu,t5@mu),(22,p22,t22,p22@mu,t22@mu),
                          (63,p5,p5,p5@scales,p*merged+(1-p)*scales[2])]:
            for probs in (z,t):
                assert probs.min()>=0 and probs.max()<=1 and abs(sum(probs)-1)<=1e-12
            assert np.isfinite([x,y,direct]).all() and min(x,y,direct)>0
            cells[b,k]=(z,t,x,y,direct)
    return cells

def group_fit(p,cut):
    z=mature(p,cut).sort_values(['h','ticker','date'])
    fitted={}
    assert not z.duplicated(['h','ticker','date']).any() and z.date.lt(z.tp).all()
    for h in H:
        jobs={};eligible={}
        for t in sorted(TICKERS):
            v=z[z.ticker.eq(t)&z.h.eq(h)]
            level=moment(v) if len(v)>=22 else np.nan
            q=v[v.b.ge(0)&v.kind.ge(0)] if len(v)>=22 else v.iloc[:0]
            jobs[t]=(len(v),level,q)
            if len(q)>=22:
                eligible[t]=q.assign(r=q.rv/(q.B*level))
        for t,(n,level,q) in jobs.items():
            cells={}
            if t in eligible:
                other=[w for name,w in eligible.items() if name!=t]
                donor=pd.concat(other) if other else eligible[t].iloc[:0]
                assert not donor.ticker.eq(t).any()
                cells=params(eligible[t],donor,h)
            fitted[h,t]=(level,n,len(q),cells)
            for b in range(4):
                counts=np.bincount(q.kind[q.b.eq(b)],minlength=3)
                for k in K:
                    rec=dict(cut=str(pd.Timestamp(cut).date()),ticker=t,h=h,b=b,k=k,n=n,eligible=len(q),level=level,active=bool(cells),
                             s_count=counts[0],k_count=counts[1],n_count=counts[2])
                    if cells:
                        a,u,x,y,f=cells[b,k]
                        rec.update(ps=a[0],pk=a[1],pn=a[2],ts=u[0],tk=u[1],tn=u[2],mult=x,control=y,direct=f)
                    COEF.append(rec)
    return fitted

def fit(p,cut):
    return earlier.legacy_fit(p,cut),group_fit(p,cut)

def decide(q,model):
    legacy,fitted=model
    d=earlier.controls(q,legacy)[1]
    result=np.repeat(d[:,None],10,axis=1)
    prob=np.full((len(q),3,2,3),np.nan)
    B=q.B.to_numpy()
    for (h,t,b),ix in q.groupby(['h','ticker','b']).indices.items():
        level,_,_,cells=fitted[h,t]
        ix=ix[B[ix]>0]
        if not len(ix) or not np.isfinite(level):continue
        f=B[ix]*level
        result[ix,:]=f[:,None]
        if cells and b>=0:
            for j,k in enumerate(K):
                p,t0,m,c,v=cells[b,k]
                result[ix,j]=m*f
                result[ix,3+j]=c*f
                result[ix,6+j]=v*f
                prob[ix,j,:,:]=np.stack([p,t0])
    available=np.isfinite(prob[:,0,0,0])
    return result[:,:3],d,result[:,9],result[:,3:6],result[:,6:9],available,prob

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    earlier.old.EARLY_APPROVED=EARLY_APPROVED
    earlier.old.FINAL_APPROVED=FINAL_APPROVED
    raw=earlier.old.read_raw(end)
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query("end==@end").set_index("ticker")
    source=pd.read_parquet(old.last.PRICE,columns=['ticker','date','rv','jump','bv'],filters=[('date','>=',old.last.START0),('date','<=',pd.Timestamp(end)),('ticker','in',list(TICKERS))]).sort_values(['ticker','date']).reset_index(drop=True)
    pd.testing.assert_frame_equal(source[['ticker','date','rv']],raw[['ticker','date','rv']].reset_index(drop=True),check_exact=True)
    assert source.date.between(old.last.START0,end).all() and source.jump.between(0,source.rv).all()
    for t,b in source.groupby('ticker'):
        file=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        rows=audit.read(file,['timestamp','open','close'],end)
        known=refs.loc[t]
        sha=audit.sha(rows)
        assert len(rows)==known.rows and sha==known.sha256 and known.source_sha==audit.sha(b)
        bars=old.bar_summary(rows)
        assert list(bars.index)==list(b.date)
        for field,column in [('rv','y'),('bv','bv'),('jump','j')]:
            np.testing.assert_allclose(bars[column],b[field],rtol=1e-10,atol=1e-14)
        np.testing.assert_array_equal(bars.j.gt(0.).to_numpy(),b.jump.gt(0.).to_numpy())
        SOURCES.append(dict(end=end,ticker=t,source_sha=known.source_sha,rows=len(rows),sha256=sha))
    STATES[id(raw)]=axes(source),source
    return raw

def pairs(raw):
    state,source=STATES[id(raw)]
    p=earlier.old.pairs(raw)
    target=source[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'})
    return assign(state,p.merge(target,on=['ticker','tp'],how='left',validate='many_to_one'),True)

def attach(raw,query):
    return assign(STATES[id(raw)][0],earlier.old.attach(raw,query))

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];prob=[]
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
                x,D,I,T,v,ok,_=decide(q,model)
                rates=np.column_stack([q.B,D,I,x,T,v])
                assert (rates>0).all() and np.isfinite(rates).all()
                scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                _,_,_,_,_,av,pr=decide(allq,model)
                valid=av & allq.kind.ge(0).to_numpy()
                onehot=np.eye(3)[allq.kind.to_numpy()[valid]]
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=scores[0],model=scores[j+3],delta=scores[j+3]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[j+6],unbounded=scores[j+9]))
                    c=onehot.sum(axis=0).astype(int)
                    rec=dict(branch=branch,block=block,h=h,k=k,n=len(onehot),s_count=c[0],k_count=c[1],n_count=c[2])
                    if len(onehot):
                        avg=pr[valid,j].mean(axis=0)
                        brier=((pr[valid,j]-onehot[:,None,:])**2).sum(axis=2).mean(axis=0)
                        rec.update(ps=avg[0,0],pk=avg[0,1],pn=avg[0,2],ts=avg[1,0],tk=avg[1,1],tn=avg[1,2],brier=brier[0],brier_t=brier[1])
                    prob.append(rec)
                if block==str(year):
                    for j,rule in zip(range(1,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    for t in TICKERS:
                        ids=q.ticker.eq(t).to_numpy()
                        good=ids&ok
                        _,n,eligible,_=model[1][h,t]
                        y=q.rv.to_numpy()[ids]
                        for j,k in enumerate(K):
                            def count(ref):return int((abs(np.log(x[good,j]/ref[good]))>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=t,k=k,n=n,eligible=eligible,available=int(good.sum()),changed=count(I),changed_v=count(v[:,j]),changed_t=count(T[:,j]),better_t=bool(loss(y,x[ids,j]).mean()<loss(y,T[ids,j]).mean())))
            print('EARLY',branch,block,flush=True)
    frame=pd.DataFrame(rows)
    cc=pd.DataFrame(COEF).drop_duplicates()
    assert len(cc)==13*3*17*4*3
    for name,table in [('validation',frame),('unbounded',frame[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})),('diagnostics',diagnostics),('decomposition',parts),('sources',SOURCES),('coef',cc),('inputs',INPUTS),('calibration',prob)]:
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
        V,_,_,_,_,effective,_=decide(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=568):
    assert FINAL_APPROVED and n==568
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H568_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_568/{name}_{period}_h{h}.parquet')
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
        pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_568.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_568.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_568.csv',index=False)
        raise ValueError('independent pass exceeds threshold')
    previous.metrics.old.RULES[568]=rules
    previous.metrics.audit(568,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[568]=rules;previous.core.binding.retained_baseline(568);previous.metrics.old.rmse_comparison(568)
    for rule in rules:previous.metrics.old.benchmark_tables(568,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_568/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    raw=pd.DataFrame(NUMERICAL)
    raw.to_csv(ROOT/'proverka/NUMERICS_RAW_568.csv',index=False)
    ordered=raw.drop_duplicates()
    assert len(ordered)==27 and not ordered.duplicated(['period','h','k']).any()
    assert ordered.n.sum()==752043 and not FAIL
    ordered.to_csv(ROOT/'proverka/NUMERICS_568.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_568.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_568.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_568.csv',index=False)
    print('568 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=="__main__":
    import sys
    guard()
    assert sys.argv[1:]==["--final-approved"]
    assert (OUT/'coef.csv').is_file()
    FINAL_APPROVED=True
    for period in ('full','T2019','extended'):
        _,hist=final_history(period)
        start,cut=('2019Q2','2018-01-01') if period=='T2019' else ('2017Q2','2016-01-01')
        end={'full':'2025Q4','T2019':'2019Q4','extended':'2026Q1'}[period]
        for c in [pd.Timestamp(cut),*[p.start_time for p in pd.period_range(start,end,freq='Q')]]:
            registered_model(period,c)
        print('K571',period,'history, labels, states and coefficients ready',flush=True)
    pd.DataFrame(COEF).to_csv(ROOT/'proverka/COEF_568.csv',index=False)
    assert (ROOT/'krug_568/REZ.csv').is_file()
    audit_final()
