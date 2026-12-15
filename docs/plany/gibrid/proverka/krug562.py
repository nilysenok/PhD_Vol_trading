"""Independent K565: only own prior audits are imported; final gate is closed."""
import argparse
from math import fsum
import numpy as np
import pandas as pd
import krug560 as old
from krug560 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_562'
W=old.W+('first','concentration')
EXTRA=('donor562','overlapE','overlapL','iE','iL','jE','jL','bothE','bothL','crossEL')
WK={5:W,22:W,63:old.W+EXTRA}
COLS=W+('x5','x22')+EXTRA+('x63',)
STATES={};COEF=[];SOURCES=[]

def returns(bars,ticker):
    stamp=pd.DatetimeIndex(bars.timestamp);assert stamp.is_unique and stamp.is_monotonic_increasing
    close=bars.close.to_numpy();assert np.isfinite(close).all() and (close>0).all()
    good=(stamp[1:]-stamp[:-1]==pd.Timedelta(minutes=10)) & (stamp[1:].normalize()==stamp[:-1].normalize())
    if ticker=='IRAO':good &= stamp[1:].normalize()!=BAD
    # Valid start = end minus 10min, hence exact matching on end alone suffices.
    return pd.Series(np.log(close[1:][good]/close[:-1][good]),index=stamp[1:][good])

def split(stamp):
    day=stamp.normalize();index,unique=pd.factorize(day,sort=False)
    n=np.bincount(index);m=n//2
    slot=np.arange(len(index))-(n.cumsum()-n)[index]
    return index,unique,m,slot<m[index],slot>=(n-m)[index]

def halves(ret,t):
    y=ret[t];index,dates,m,early,late=split(y.index)
    matrix=np.zeros((len(dates),len(EXTRA)+1))
    for j in sorted(ret):
        if j==t:continue
        other=ret[j].reindex(y.index).to_numpy();assert not np.isinf(other).any()
        def pair(side):
            take=side & np.isfinite(other);labels=index[take]
            counts=np.bincount(labels,minlength=len(dates))
            def amplitude(r):
                values=r[take]
                numerator=np.bincount(labels,weights=values,minlength=len(dates))
                den=np.sqrt(counts*np.bincount(labels,weights=values**2,minlength=len(dates)))
                return np.divide(numerator,den,out=np.zeros(len(dates)),where=den>0)
            return counts,amplitude(y.to_numpy()),amplitude(other)
        a,e,f=pair(early);b,l,g=pair(late)
        ok=(a>=2)&(b>=2)
        matrix[ok,0]+=1
        matrix[ok,1:]+=np.column_stack([a[ok]/m[ok],b[ok]/m[ok],e[ok],l[ok],f[ok],g[ok],
            (e*f)[ok],(l*g)[ok],(f*l+e*g)[ok],(f*l-e*g)[ok]])
    usable=matrix[:,0]>=2
    matrix[usable,1:]/=matrix[usable,:1];matrix[usable,0]/=16
    return pd.DataFrame(matrix[usable],index=dates[usable],columns=EXTRA+('x63',))

def features(bars):
    ret={t:returns(b,t) for t,b in bars.items()}
    return {t:halves(ret,t) for t in bars}

def merge_profile(p,daily):
    v=p.reindex(columns=COLS).copy();v['x5']=v['x22']
    v[list(EXTRA)+['x63']]=daily.reindex(v.index)
    v.loc[~(p.event.notna() & p.freq.notna()),:]=np.nan
    return v

def read_raw(end):
    assert EARLY_APPROVED and end in ('2016-12-31','2018-12-31') or FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03')
    old.EARLY_APPROVED=EARLY_APPROVED;old.FINAL_APPROVED=FINAL_APPROVED
    raw=old.read_raw(end);_,source=old.prev.last.STATES[id(raw)]
    refs=pd.read_csv(ROOT/'g006/parts/a558/sources.csv').query('end==@end').set_index('ticker');bars={}
    for t in TICKERS:
        path=old.prev.audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(t+'.parquet')
        b=old.prev.audit.read(path,['timestamp','open','close'],end);sha=old.prev.audit.sha(b)
        assert len(b)==refs.loc[t,'rows'] and sha==refs.loc[t,'sha256']
        SOURCES.append(dict(end=end,ticker=t,rows=len(b),sha256=sha));bars[t]=b
    day=features(bars);profiles={}
    for t,p in old.STATES[id(raw)].items():
        profiles[t]=merge_profile(p,day[t])
    STATES[id(raw)]=profiles
    return raw

def append(raw,q):
    out=np.full((len(q),len(COLS)),np.nan)
    for t,ix in q.groupby('ticker').indices.items():
        p=STATES[id(raw)][t];dates=pd.DatetimeIndex(q.date.iloc[ix]);pos=p.index.searchsorted(dates,side='left')-1
        good=(pos>=21)&q.B.iloc[ix].gt(0).to_numpy();ids=ix[good];part=p.iloc[pos[good]].copy()
        assert (part.index<dates[good]).all()
        part.logB=np.log(q.B.to_numpy()[ids]);part.logY=np.log(part.logY.to_numpy()/q.B.to_numpy()[ids]);out[ids]=part.to_numpy()
    return pd.concat([q,pd.DataFrame(out,columns=COLS,index=q.index)],axis=1)

def pairs(raw):
    _,s=old.prev.last.STATES[id(raw)];p=old.prev.earlier.old.pairs(raw)
    return append(raw,p.merge(s[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'}),on=['ticker','tp'],how='left',validate='many_to_one'))

def moment(X,y,w):
    return np.einsum('ij,i,ik->jk',X,w,X),np.einsum('ij,i,i->j',X,w,y)

def schur(M,b):
    # Eliminate W only. The common slope is regularised once, after pooling.
    proj=np.linalg.solve(M[:-1,:-1]+22*np.eye(len(b)-1),M[:-1,-1])
    h=M[-1,-1]-np.einsum('i,i->',M[:-1,-1],proj)
    assert h>=-1e-9
    return max(0.,h),b[-1]-np.einsum('i,i->',b[:-1],proj)

def centers(pack):
    priors={}
    if not pack:return priors
    keys=sorted(pack)
    hs={j:schur(*pack[j]['moment']) for j in keys}
    for t in keys:
        donors=[j for j in keys if j!=t];a={(k,case):0. for k in K for case in 'PVT'}
        priors[t]=a
        if not donors or not pack[t]['param'][0][-1]:continue
        a[5,'P']=fsum(hs[j][1] for j in donors)/(22+fsum(hs[j][0] for j in donors))
        M,g=(np.sum([pack[j]['moment'][n] for j in donors],axis=0) for n in (0,1))
        a[5,'V']=g[-1]/(22+M[-1,-1]);h,v=schur(M,g);a[22,'V']=v/(22+h)
        day=np.concatenate([pack[j]['tp'] for j in donors])
        _,idates,count=np.unique(day,return_inverse=True,return_counts=True)
        weights=np.concatenate([pack[j]['w'] for j in donors])
        D=np.vstack([np.column_stack((pack[j]['X'],pack[j]['z'])) for j in donors])
        sums=np.bincount(idates,weights=weights)
        means=np.stack([np.bincount(idates,weights=weights*x)/sums for x in D.T],axis=1)
        within=D-means[idates];within[count[idates]==1]=0.
        h,v=schur(*moment(within[:,:-1],within[:,-1],weights))
        a[22,'P']=v/(22+h)
    return priors

def solve(M,b,prior):
    matrix=M+22*np.eye(len(b));rhs=b.copy();rhs[-1]+=22*prior
    beta=np.linalg.solve(matrix,rhs)
    residual=np.max(abs(np.einsum('ij,j->i',matrix,beta)-rhs))
    assert np.isfinite(beta).all() and residual<=1e-9*max(1.,np.max(abs(rhs)))
    return beta,residual

def build(v,job,k):
    columns=list(WK[k])+[f'x{k}'];valid=np.isfinite(v[columns]).all(1);vv=v[valid];job['available'][k]=len(vv)
    if len(vv)<22 or job['c']<=0:return None
    F=vv.B.to_numpy()*(job['c']+job['d'])
    r=vv.rv.to_numpy()/F;w=(1+r)/2;z=(r-1)/(1+r)
    X,param=old.prev.design(vv[columns].to_numpy())
    return dict(X=X,param=param,w=w,z=z,tp=vv.tp.to_numpy(),moment=moment(X,z,w))

def fit(p,cut):
    base=old.prev.earlier.legacy_fit(p,cut)
    mask=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p[mask].sort_values(['h','ticker','date']);jobs={};counts={}
    for h in H:
        pack={};groups={t:v for t,v in z[z.h.eq(h)].groupby('ticker')}
        for t in TICKERS:
            v=groups.get(t,z.iloc[:0]);counts[h,t]=len(v);job=old.payload(v)
            if job is None:continue
            job.update(co={},available={},data={});jobs[h,t]=job
            x=build(v,job,5);job['available'][22]=job['available'][5]
            if x is not None:pack[t]=x
            job['data']={5:x,22:x,63:build(v,job,63)}
        priors=centers(pack)
        for t in TICKERS:
            if (h,t) not in jobs:continue
            job=jobs[h,t]
            for k,info in job['data'].items():
                if info is None:continue
                for name in 'PVT':
                    M,b=info['moment'];prior=priors[t][k,name] if k!=63 else 0.
                    if k==63 and name=='V':M,b=M[:-1,:-1],b[:-1]
                    if k==63 and name=='T':M,b=moment(info['X'],info['z'],np.ones_like(info['z']))
                    beta,err=solve(M,b,prior)
                    job['co'][k,name]=(info['param'],beta,err,prior)
                    rec=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=t,k=k,model=name,n=job['n'],available=job['available'][k],c=job['c'],d=job['d'],q=job['q'],residual=err,prior=prior)
                    rec.update({f'b{j}':a for j,a in enumerate(beta)});COEF.append(rec)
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
            columns=list(WK[k])+[f'x{k}'];x=q[columns].to_numpy()[ids];good=np.isfinite(x).all(1);ii=ids[good]
            ok[ii,j]=True
            Z=old.prev.design(x[good],job['co'][k,'P'][0])[0]
            for col,(name,dest) in enumerate([('P',P),('V',V),('T',T)]):
                beta=job['co'][k,name][1]
                a=np.einsum('ij,j->i',Z[:,:len(beta)],beta);arg[ii,j,col]=a
                dest[ii,j]=I0[ii]*np.exp(2*np.arcsinh(a))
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
            print('EARLY562',branch,block,flush=True)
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
def attach(raw,q):return append(raw,old.prev.earlier.old.attach(raw,q))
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
def forecasts(period,h,n=562):
    assert FINAL_APPROVED and n==562
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H562_{rule}';p=base.copy();F,B,beta=old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready562']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_562.csv').exists()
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H562_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_562.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H562_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready562.to_numpy()
                wait(DATA/f'krug_562/{name}_{period}_h{h}.parquet')
                saved=old.compact519.read(DATA/f'krug_562/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent562',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_562.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_562.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_562.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_562/CHANNELS.csv')
    previous.metrics.old.RULES[562]=rules
    previous.metrics.audit(562,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[562]=rules;previous.core.binding.retained_baseline(562);previous.metrics.old.rmse_comparison(562)
    for rule in rules:previous.metrics.old.benchmark_tables(562,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_562/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_562.csv',index=False)
    print('PASS independent562 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved;assert EARLY_APPROVED != FINAL_APPROVED
    if EARLY_APPROVED:early()
    else:audit_final()
