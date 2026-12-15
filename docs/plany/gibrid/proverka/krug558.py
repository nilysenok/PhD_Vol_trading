"""K561, independent AR measurement and constrained slope verification."""
import argparse, math
from math import fsum, sqrt
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.special import erf
import krug548 as earlier
from krug548 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition
from krug513 import PRICE
from krug522 import audit
OUT=ROOT/'proverka/early_558'
EARLY_APPROVED=False
FINAL_APPROVED=False
BASE='H152_P22'
START=pd.Timestamp('2014-10-01')
START0=pd.Timestamp('2014-01-01')
COEF=[];MEAS=[];MOM=[];SOURCES=[];NUMERICAL=[]
STATES={}
RATE=22/12

def center(y):
    if not len(y):return np.nan,np.nan
    a=fsum(y)/len(y)
    return a,sqrt(fsum((v-a)**2 for v in y)/len(y))

def equation(n,m,r1,r2):
    if not n or not m:return 0.,0.,True
    ceiling=n/(n+1)
    a=np.clip(r1,0.,ceiling)
    if a<=1/sqrt(n):return 0.,0.,True
    phi=min(ceiling,max(a,r2/a))
    return phi,sqrt(a/phi),False

def calibrate(v,end):
    assert set(v.ticker)==set(TICKERS) and not v.duplicated(['date','ticker']).any()
    v=v.sort_values(['ticker','date']).reset_index(drop=True)
    dates={};scale={};signals={};profiles={}
    for t,sub in v.groupby('ticker'):
        dt=pd.DatetimeIndex(sub.date);dates[t]=dt
        cont=(sub.rv-sub.jump).to_numpy(copy=True)
        if t=='IRAO':cont[dt==BAD]=np.nan
        ok=(dt>=START0)&(dt<START)&(cont>0)&np.isfinite(cont)
        scale[t]=np.median(cont[ok]) if ok.sum()>=22 else np.nan
        profiles[t]=pd.Series([math.log1p(y/scale[t]) for y in cont],index=dt)
    panel=pd.DataFrame(profiles)[list(sorted(TICKERS))]
    for t in sorted(TICKERS):
        own=profiles[t].to_numpy()
        others=panel.drop(columns=t).loc[dates[t]].to_numpy()
        market=np.array([fsum(row)/16 for row in others])
        for k,y in zip(K,(own,market,own-market)):
            start=(dates[t]<START)&(dates[t]>=START0)&np.isfinite(y)
            cnt=int(start.sum())
            mu,std=center(y[start])
            signals[t,k]=(y-mu)/std if cnt>=22 and std>0 else np.full(len(y),np.nan)
            MEAS.append(dict(end=end,ticker=t,k=k,n=cnt,s0=scale[t],mu=mu,std=std))
    params={}
    for k in K:
        quant=[]
        for lag in (1,2):
            products=[];days=set()
            for t,dt in dates.items():
                w=signals[t,k];z=w[lag:]*w[:-lag]
                ok=np.isfinite(z)&(dt[lag:]<START)&(dt[:-lag]>=START0)
                products.extend(z[ok]);days.update(dt[lag:][ok])
            n=len(products)
            quant.extend([n,len(days),fsum(products)/n if n else np.nan])
        n1,d1,r1,n2,d2,r2=quant
        phi,lam,weak=equation(n1,n2,r1,r2)
        MOM.append(dict(end=end,k=k,n1=n1,n2=n2,dates1=d1,dates2=d2,r1=r1,r2=r2,phi=phi,lam=lam,weak=weak))
        params[k]=phi,lam
    filtered={}
    for (t,k),y in signals.items():
        keep=dates[t]>=START;dt=dates[t][keep]
        filtered[t,k]=(dt,filter_path(y[keep],*params[k]),params[k])
    return filtered

def filter_path(values,phi,lam):
    # Store posterior on d. Lookup at s uses only d strictly earlier.
    m,V=0.,1.;states=[]
    for w in values:
        observed=np.isfinite(w)
        if observed:
            if lam==1:m,V=w,0.
            else:
                variance=(1-lam*lam)+lam*lam*V
                m=m+(w-lam*m)*(lam*V/variance)
                V=V*(1-lam*lam)/variance
        assert np.isfinite(m) and 0<=V<=1+1e-14
        one=lam*w if observed else 0.
        states.append([m,V,one,1-lam*lam if observed else 1.,float(not observed)])
        m=phi*m;V=1-phi**2*(1-V)
    return np.array([[0.,1.,0.,1.,1.],*states])

def X(m,V,a):
    return .5*erf((a*m)/np.sqrt(2*(2-a*a*(1-V))))

def features(history,q):
    assert q.date.ge(START).all()
    result=q.copy()
    for k in K:
        out=np.zeros((len(q),3))
        for t,ids in q.groupby('ticker').indices.items():
            dt,s,(phi,lam)=history[t,k]
            dates=pd.DatetimeIndex(q.date.iloc[ids])
            before=dt.searchsorted(dates,side='left')
            assert (dt[before[before>0]-1]<dates[before>0]).all()
            m,V,onem,oneV,missing=s[before].T
            a=np.power(phi,q.h.iloc[ids].to_numpy()+1)
            out[ids]=np.column_stack([X(m,V,a),X(onem,oneV,a),missing])
        result[[f'x{k}',f'v{k}',f'miss{k}']]=out
    return result

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    earlier.old.EARLY_APPROVED=EARLY_APPROVED
    earlier.old.FINAL_APPROVED=FINAL_APPROVED
    raw=earlier.old.read_raw(end)
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query("end==@end").set_index('ticker')
    source=pd.read_parquet(PRICE,columns=['ticker','date','rv','jump','bv'],filters=[('date','>=',START0),('date','<=',pd.Timestamp(end)),('ticker','in',list(TICKERS))]).sort_values(['ticker','date']).reset_index(drop=True)
    for t,b in source.groupby('ticker'):
        sha=audit.sha(b)
        assert sha==refs.at[t,'source_sha'],(t,sha,refs.at[t,'source_sha'])
        SOURCES.append(dict(end=end,ticker=t,n=len(b),source_sha=sha))
    assert source.date.between(START0,end).all() and source.date.min()==pd.Timestamp('2014-06-09')
    pd.testing.assert_frame_equal(source[['ticker','date','rv']],raw[['ticker','date','rv']].reset_index(drop=True),check_exact=True)
    assert source.jump.between(0,source.rv).all()
    np.testing.assert_allclose(np.maximum(source.rv-source.bv,0.),source.jump,atol=1.e-14,rtol=1.e-10)
    STATES[id(raw)]=calibrate(source,end),source
    return raw

def pairs(raw):
    history,source=STATES[id(raw)]
    p=earlier.old.pairs(raw)
    late=p.date.ge(START)
    extra=features(history,p[late])
    for col in extra.columns.difference(p.columns):p[col]=extra[col]
    target=source[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'})
    return p.merge(target,on=['ticker','tp'],how='left',validate='many_to_one')

def attach(raw,query):
    return features(STATES[id(raw)][0],earlier.old.attach(raw,query))

def slopes(q):
    n=len(q)
    C=((q.rv-q.target_jump)/q.B).to_numpy()
    D=(q.target_jump/q.B).to_numpy()
    R=C+D
    assert np.isfinite(R).all() and min(C)>=0 and min(D)>=0
    f=fsum(C)/fsum(R) if fsum(R)>0 else .5
    c=(fsum(C)+22*f)/(n+22)
    d=(fsum(D)+22*(1-f))/(n+22)
    stats={}
    for k in K:
        for model,y,b,x in [('P',C,c,q[f'x{k}']),('T',R,c+d,q[f'x{k}']),('V',C,c,q[f'v{k}'])]:
            X=x.to_numpy()
            G=fsum(X*(y-b));Hess=fsum(X*X)
            stats[k,model]=dict(n=n,c=c,d=d,H=Hess,G=G,sd_x=center(X)[1])
    return stats

def optimize(r,others,which):
    b=r['c']+(r['d'] if which=='T' else 0.)
    par=fsum(q['G'] for q in others)/(RATE+fsum(q['H'] for q in others))
    pre=(r['G']+RATE*par)/(r['H']+RATE)
    limit=1.98*b
    beta=max(-limit,min(pre,limit))
    g=(r['H']+RATE)*beta-r['G']-RATE*par
    assert abs(beta-max(-limit,min(beta-g,limit)))<=1e-9
    return dict(**r,parent=par,beta=beta,limited=abs(pre)>limit)

def fit(p,cut):
    base=earlier.legacy_fit(p,cut)
    eligible=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[eligible].sort_values(['h','ticker','date'])
    assert z.tp.lt(cut).all() and z.date.lt(z.tp).all() and not z.duplicated(['h','ticker','date']).any()
    active={};counts={};grouped=z.groupby(['h','ticker']).indices
    for h in H:
        jobs={}
        for t in sorted(TICKERS):
            ids=grouped.get((h,t),[]);counts[h,t]=len(ids)
            if len(ids)>=22:jobs[t]=slopes(z.iloc[ids])
        for t in sorted(TICKERS):
            record=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t)
            if t in jobs:active[h,t]={}
            for k in K:
                for which in ('P','T','V'):
                    row=dict(**record,k=k,model=which)
                    if t not in jobs:COEF.append(dict(**row,n=counts[h,t]));continue
                    peers=[rec[k,which] for j,rec in jobs.items() if j!=t]
                    sol=optimize(jobs[t][k,which],peers,which)
                    COEF.append(dict(**row,**sol))
                    active[h,t][k,which]=sol
    return base,active,counts

def decide(q,model):
    legacy,active,counts=model;D0=earlier.controls(q,legacy)[1]
    result=np.repeat(D0[:,None],10,axis=1)
    available=np.zeros(len(q),bool)
    for key,ids in q.groupby(['h','ticker']).indices.items():
        if key not in active:continue
        use=ids[q.B.to_numpy()[ids]>0]
        if not len(use):continue
        coeff=active[key]
        a=coeff[5,'P'];level=a['c']+a['d'];B=q.B.to_numpy()[use]
        result[use,0]=level*B
        for j,k in enumerate(K):
            for i,which in enumerate(('P','T','V')):
                x=q[('v' if which=='V' else 'x')+str(k)].to_numpy()[use]
                result[use,1+j+3*i]=B*(level+coeff[k,which]['beta']*x)
        available[use]=True
    assert np.isfinite(result[available]).all() and (result[available]>0).all()
    return result[:,1:4],D0,result[:,0],result[:,4:7],result[:,7:],available

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,D,I,T,v,ok=decide(q,model)
                rates=np.column_stack([q.B,D,I,x,T,v])
                scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=scores[0],model=scores[j+3],delta=scores[j+3]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[j+6],unbounded=scores[j+9]))
                if block==str(year):
                    for j,rule in zip(range(1,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
                    for t in TICKERS:
                        available=q.ticker.eq(t).to_numpy()&ok;n=model[2][h,t]
                        for j,k in enumerate(K):
                            changed=(abs(np.log(x[available,j]/I[available]))>1e-12).sum()
                            mx,sx=center(q[f'x{k}'].to_numpy()[available])
                            diagnostics.append(dict(branch=branch,h=h,ticker=t,k=k,n=n,available=int(available.sum()),changed=changed,mean_x=mx,sd_x=sx,missing=int(q[f'miss{k}'].to_numpy()[available].sum())))
            print('EARLY',branch,block,flush=True)
    for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('sources',SOURCES),('coef',COEF),('inputs',INPUTS),('scales',MEAS),('calibration',MOM)]:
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
        V,_,_,_,_,effective=decide(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=558):
    assert FINAL_APPROVED and n==558
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H558_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_558/{name}_{period}_h{h}.parquet')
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
    for name,table in [('COEF',COEF),('GRID',SOURCES),('MEAS',MEAS),('MOM',MOM),('NUMERICS_INDEPENDENT',NUMERICAL)]:
        pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_558.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_558.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_558.csv',index=False)
        raise ValueError('independent pass exceeds threshold')
    previous.metrics.old.RULES[558]=rules
    previous.metrics.audit(558,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[558]=rules;previous.core.binding.retained_baseline(558);previous.metrics.old.rmse_comparison(558)
    for rule in rules:previous.metrics.old.benchmark_tables(558,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_558/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    raw=pd.DataFrame(NUMERICAL)
    raw.to_csv(ROOT/'proverka/NUMERICS_RAW_558.csv',index=False)
    ordered=raw.drop_duplicates()
    assert len(ordered)==27 and not ordered.duplicated(['period','h','k']).any()
    assert ordered.n.sum()==752043 and not FAIL
    ordered.to_csv(ROOT/'proverka/NUMERICS_558.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_558.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_558.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_558.csv',index=False)
    print('558 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');parser.add_argument("--verify",action="store_true");args=parser.parse_args();VERIFY=args.verify
    EARLY_APPROVED=not args.final_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
