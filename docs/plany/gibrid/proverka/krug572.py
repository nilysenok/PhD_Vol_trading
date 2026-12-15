"""Independent K575: terminal silence and three distinct conditional moments."""
from math import comb, fsum
import argparse
import hashlib
import subprocess
import numpy as np
import pandas as pd
import krug571 as clock
from krug571 import ROOT,DATA,TICKERS,K,H,BAD,START,loss,decomposition

EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_572'
STATES={};COEF=[];SOURCES=[]

def pause(M,N,c):
    assert all(isinstance(v,(int,np.integer)) for v in (M,N,c))
    assert M>=0 and 0<=N<=M and 0<=c<=M
    if N<2:return -1
    assert c<=M-N
    return int(2*comb(M-c,N)<=comb(M,N))

def history(profile):
    axis=pd.DatetimeIndex(profile.index)
    assert axis.is_unique and axis.is_monotonic_increasing
    Z=np.full(len(axis),-1,int)
    for i,row in enumerate(profile[['M','N','age']].to_numpy()):
        if np.isfinite(row).all():
            assert np.equal(row,np.rint(row)).all()
            Z[i]=pause(*map(int,row))
    b=np.full(len(axis),-1,int)
    valid=(Z[1:]>=0)&(Z[:-1]>=0)
    at=np.flatnonzero(valid)+1
    b[at]=2*Z[at]+Z[at-1]
    return pd.DataFrame(dict(Z=Z,b=b),index=axis)

def assign(states,q,labels=False):
    b=np.full(len(q),-1,int);a=b.copy()
    u=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in q.groupby('ticker').indices.items():
        table=states[ticker];axis=pd.DatetimeIndex(table.index)
        loc=axis.searchsorted(q.date.iloc[ix],side='left')-1
        active=loc>=0;rows=ix[active];src=loc[active]
        assert (axis[src]<q.date.iloc[rows]).all()
        b[rows]=table.b.to_numpy()[src];a[rows]=table.Z.to_numpy()[src]
        u[rows]=axis.to_numpy()[src]
    ans=q.assign(b=b,a=a,state_source=u)
    if labels:
        y=ans.rv.to_numpy();B=ans.B.to_numpy();J=ans.target_jump.to_numpy()
        valid=np.isfinite(y)&np.isfinite(B)&np.isfinite(J)&(B>0)&(y>=0)
        assert (J[valid]>=0).all() and (J[valid]<=y[valid]).all()
        kind=np.full(len(q),-1,int)
        kind[valid]=np.where(y[valid]>B[valid],np.where(J[valid]>y[valid]/2,0,1),2)
        if 'drop_train' in ans:kind[ans.drop_train.to_numpy(bool)]=-1
        kind[ans.ticker.eq('IRAO')&ans.tp.eq(BAD)]=-1
        ans['kind']=kind
    return ans

def read_raw(end):
    assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03'))
    clock.EARLY_APPROVED=EARLY_APPROVED;clock.FINAL_APPROVED=FINAL_APPROVED
    raw=clock.read_raw(end)
    profiles=clock.STATES[id(raw)]
    state={name:history(tab) for name,tab in profiles.items()}
    STATES[id(raw)]=state
    for ticker,tab in state.items():
        norm=tab.reset_index(names='date')
        sha=hashlib.sha256(pd.util.hash_pandas_object(norm,index=False).to_numpy().tobytes()).hexdigest()
        SOURCES.append(dict(end=end,ticker=ticker,n=len(tab),available=int(tab.b.ge(0).sum()),state_sha=sha))
    return raw

def pairs(raw):return assign(STATES[id(raw)],clock.mass.pairs(raw),True)
def attach(raw,q):return assign(STATES[id(raw)],clock.mass.attach(raw,q))

def mature(p,cut):
    keep=p.date.ge(START)&p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    if 'drop_train' in p:keep&=~p.drop_train
    return p[keep]

def smooth(values,parent):
    return (fsum(values)+22*parent)/(len(values)+22)

def parameters(own,donors):
    assert not set(own.ticker).intersection(set(donors.ticker))
    def hierarchical(selector,value,parent):
        for table in (donors,own):
            part=table[selector(table)]
            parent=smooth(value(part),parent)
        return parent
    all_=lambda t:np.ones(len(t),bool)
    high=lambda t:t.kind.lt(2)
    qa0=hierarchical(all_,lambda t:t.kind.lt(2).to_numpy(float),.5)
    da0=hierarchical(high,lambda t:t.kind.eq(0).to_numpy(float),.5)
    mu0=np.array([hierarchical(lambda t,c=c:t.kind.eq(c),lambda t:t.r.to_numpy(),1.) for c in range(3)])
    m0=hierarchical(all_,lambda t:t.r.to_numpy(),1.)
    result={}
    for a in range(2):
        v=own[own.b.floordiv(2).eq(a)]
        qa=smooth(v.kind.lt(2).to_numpy(float),qa0)
        high_v=v[v.kind.lt(2)]
        da=smooth(high_v.kind.eq(0).to_numpy(float),da0)
        mua=np.array([smooth(v.r[v.kind.eq(c)].to_numpy(),mu0[c]) for c in range(3)])
        ma=smooth(v.r.to_numpy(),m0)
        t=np.array([qa*da,qa*(1-da),1-qa])
        for b in (2*a,2*a+1):
            w=v[v.b.eq(b)]
            qb=smooth(w.kind.lt(2).to_numpy(float),qa)
            high_w=w[w.kind.lt(2)]
            db=smooth(high_w.kind.eq(0).to_numpy(float),da)
            mub=np.array([smooth(w.r[w.kind.eq(c)].to_numpy(),mua[c]) for c in range(3)])
            direct=smooth(w.r.to_numpy(),ma)
            p5=np.array([qb*da,qb*(1-da),1-qb])
            p22=np.array([qa*db,qa*(1-db),1-qa])
            counts=np.bincount(w.kind,minlength=3)
            for k,prob,scale in [(5,p5,mua),(22,p22,mua),(63,t,mub)]:
                assert prob.min()>=0 and prob.max()<=1 and abs(fsum(prob)-1)<=1e-12
                value=fsum(prob*scale);control=fsum(t*mua)
                assert np.isfinite([value,control,direct]).all() and min(value,control,direct)>0
                result[b,k]=(prob.copy(),t.copy(),value,control,direct,counts.copy())
    return result

def fit(p,cut):
    legacy=clock.mass.prev.earlier.legacy_fit(p,cut)
    z=mature(p,cut).sort_values(['h','ticker','date']);jobs={}
    assert not z.duplicated(['h','ticker','date']).any() and z.date.lt(z.tp).all()
    for h in H:
        inputs={};live={}
        for ticker in sorted(TICKERS):
            own=z[z.h.eq(h)&z.ticker.eq(ticker)]
            base=clock.mass.payload(own)
            level=np.nan if base is None else base['c']+base['d']
            sub=own[own.b.ge(0)&own.kind.ge(0)] if base is not None else own.iloc[:0]
            inputs[ticker]=(len(own),level,sub)
            if len(sub)>=22:live[ticker]=sub.assign(r=sub.rv/(sub.B*level))
        for ticker,(n,level,sub) in inputs.items():
            cells={}
            if ticker in live:
                others=[v for t,v in live.items() if t!=ticker]
                donor=pd.concat(others) if others else live[ticker].iloc[:0]
                cells=parameters(live[ticker],donor)
            jobs[h,ticker]=(level,n,len(sub),cells)
            for b in range(4):
                counts=np.bincount(sub.kind[sub.b.eq(b)],minlength=3)
                for k in K:
                    rec=dict(cut=str(pd.Timestamp(cut).date()),ticker=ticker,h=h,b=b,k=k,n=n,eligible=len(sub),level=level,active=bool(cells),s_count=counts[0],k_count=counts[1],n_count=counts[2])
                    if cells:
                        prob,t,value,control,direct,_=cells[b,k]
                        rec.update(ps=prob[0],pk=prob[1],pn=prob[2],ts=t[0],tk=t[1],tn=t[2],mult=value,control=control,direct=direct)
                    COEF.append(rec)
    return legacy,jobs

def decide(q,model):
    legacy,jobs=model
    D=clock.mass.prev.earlier.controls(q,legacy)[1]
    rates=np.repeat(D[:,None],10,axis=1);pr=np.full((len(q),3,2,3),np.nan)
    B=q.B.to_numpy()
    for (h,ticker,b),ix in q.groupby(['h','ticker','b']).indices.items():
        if (h,ticker) not in jobs:continue
        level,n,available,cells=jobs[h,ticker]
        ix=ix[B[ix]>0]
        if not len(ix) or not np.isfinite(level):continue
        F=B[ix]*level;rates[ix]=F[:,None]
        if b<0 or not cells:continue
        for j,k in enumerate(K):
            prob,t,value,control,direct,_=cells[b,k]
            rates[ix,j]=F*value;rates[ix,j+3]=F*control;rates[ix,j+6]=F*direct
            pr[ix,j]=np.stack([prob,t])
    return rates[:,:3],D,rates[:,9],rates[:,3:6],rates[:,6:9],np.isfinite(pr[:,0,0,0]),pr

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=False);validation=[];calibration=[];parts=[];diagnostics=[]
    old_prefix=None
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31');p=pairs(raw)
        if old_prefix is not None:
            for ticker,tab in old_prefix.items():pd.testing.assert_frame_equal(tab,STATES[id(raw)][ticker].loc[tab.index])
        else:old_prefix={t:v.copy() for t,v in STATES[id(raw)].items()}
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]+[(str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31'))]
        for block,start,end in blocks:
            model=fit(p,start)
            query=p[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
            for h in H:
                allq=query[query.h.eq(h)];q=allq[allq.rv.gt(0)]
                P,D,I,T,V,ok,_=decide(q,model)
                rates=np.column_stack([q.B,D,I,P,T,V])
                assert np.isfinite(rates).all() and (rates>0).all()
                values=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
                _,_,_,_,_,av,prob=decide(allq,model)
                usable=av&allq.kind.ge(0).to_numpy()
                onehot=np.eye(3)[allq.kind.to_numpy()[usable]]
                for j,k in enumerate(K):
                    validation.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int(allq.rv.eq(0).sum()),base=values[0],model=values[3+j],delta=values[3+j]-values[0],control=values[1],v0=values[2],diagonal=values[6+j],unbounded=values[9+j]))
                    count=onehot.sum(0).astype(int);rec=dict(branch=branch,block=block,h=h,k=k,n=len(onehot),s_count=count[0],k_count=count[1],n_count=count[2])
                    if len(onehot):
                        avg=prob[usable,j].mean(0);score=((prob[usable,j]-onehot[:,None,:])**2).sum(2).mean(0)
                        rec.update(ps=avg[0,0],pk=avg[0,1],pn=avg[0,2],ts=avg[1,0],tk=avg[1,1],tn=avg[1,2],brier=score[0],brier_t=score[1])
                    calibration.append(rec)
                if block==str(year):
                    for col,name in [(1,'C'),(2,'I'),(3,'P5'),(4,'P22'),(5,'P63')]:parts.append(dict(branch=branch,h=h,rule=name,**decomposition(q,rates[:,col])))
                    for ticker in TICKERS:
                        own=q.ticker.eq(ticker).to_numpy();good=own&ok
                        _,n,eligible,_=model[1][h,ticker]
                        y=q.rv.to_numpy()[own]
                        for j,k in enumerate(K):
                            count=lambda ref:int((abs(np.log(P[good,j]/ref[good]))>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=n,eligible=eligible,available=int(good.sum()),changed=count(I),changed_v=count(V[:,j]),changed_t=count(T[:,j]),better_t=bool(loss(y,P[own,j]).mean()<loss(y,T[own,j]).mean())))
            print('EARLY572',branch,block,flush=True)
    coef=pd.DataFrame(COEF).drop_duplicates();assert len(coef)==13*612
    tables=[('validation',validation),('calibration',calibration),('decomposition',parts),('diagnostics',diagnostics),('coef',coef),('sources',SOURCES)]
    frame=pd.DataFrame(validation);tables.append(('unbounded',frame[['branch','block','h','k','unbounded']].rename(columns={'unbounded':'loss'})))
    for name,value in tables:pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False,mode='x')
    print('PASS independent early572; prefix states exact; no final-period reads',flush=True)

# Final harness uses only independently implemented older metric and D0 auditors.
from functools import lru_cache
INPUTS=clock.old.INPUTS;CLOCK_SOURCES=clock.old.CLOCK_SOURCES;COMPONENT_SOURCES=clock.old.COMPONENT_SOURCES
COVER=[];FAIL=[];NUMERICAL=[];BASE='H152_P22'
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end);return raw,pairs(raw)
@lru_cache(None)
def registered_model(period,cut):
    model=fit(final_history(period)[1],cut)
    return model
def levels(raw,p,query,U,period):
    q=attach(raw,clock.old.control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,1);ready=np.zeros_like(X,dtype=bool);quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1');frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter));cut=frozen if quarter==initial else quarter.start_time
        V,*_=decide(q.iloc[idx],registered_model(period,cut));ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx]);ready[idx]=ok
        for i in idx[ok.all(1)]:COVER.append((period,query.h.iloc[i],query.date.iloc[i],query.ticker.iloc[i],cut))
    return X,ready
@lru_cache(None)
def forecasts(period,h,n=572):
    assert FINAL_APPROVED and n==572
    base=previous.source.stream(period,h);raw,history=final_history(period);U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy();X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H572_{rule}';p=base.copy();F,B,beta=clock.old.mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        np.testing.assert_array_equal(F[~ready[:,j]],base[BASE].to_numpy()[~ready[:,j]])
        p['ready572']=ready[:,j]
        out[rule]=p
    return out

def audit_final():
    assert FINAL_APPROVED and (ROOT/'proverka/ADMISSION_572.csv').exists()
    global previous
    previous=clock.old.load('krug507');rules=('P5','P22','P63')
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
                cols=['x1','x2','x3','b1','b2','b3','B',f'H572_{rule}']
                digest=hashlib.sha256(p[cols].to_numpy(dtype='<f8').tobytes()).hexdigest()
                records.append(dict(period=period,h=h,rule=rule,sha256=digest,rows=len(p)))
            print('frozen',period,h,flush=True)
    pd.DataFrame(records).to_csv(ROOT/'proverka/FROZEN_572.csv',index=False,mode='x')
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                rule=f'P{k}';name=f'H572_{rule}';p=forecasts(period,h)[rule]
                X=p[['x1','x2','x3']].to_numpy();F=p[name].to_numpy();B=p.B.to_numpy();ready=p.ready572.to_numpy()
                wait(DATA/f'krug_572/{name}_{period}_h{h}.parquet')
                saved=clock.old.compact519.read(DATA/f'krug_572/{name}_{period}_h{h}.parquet')
                for col in ('x1','x2','x3','b1','b2','b3','B',name):
                    delta=abs(p[col].to_numpy()-saved[col].to_numpy());assert np.isfinite(delta).all();lim=1e-14+1e-12*abs(saved[col].to_numpy())
                    for row in np.flatnonzero(delta>lim):FAIL.append(dict(period=period,h=h,k=k,col=col,ticker=p.ticker.iloc[row],date=p.date.iloc[row],tp=p.tp.iloc[row],own=p[col].iloc[row],reported=saved[col].iloc[row],delta=delta[row],limit=lim[row]))
                NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready.sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
            print('independent572',period,h,len(FAIL),'excesses',flush=True)

    for name,table in [('COEF',COEF),('GRID',SOURCES),('NUMERICS_INDEPENDENT',NUMERICAL)]:pd.DataFrame(table).to_csv(ROOT/f'proverka/{name}_572.csv',index=False)
    pd.DataFrame(COVER,columns=['period','h','date','ticker','cut']).to_csv(ROOT/'proverka/COVER_572.csv',index=False)
    if FAIL:
        pd.DataFrame(FAIL).to_csv(ROOT/'proverka/EXCEED_INDEPENDENT_572.csv',index=False);raise ValueError('independent pass exceeds threshold')
    wait(ROOT/'deep_572/CHANNELS.csv')
    previous.metrics.old.RULES[572]=rules
    previous.metrics.audit(572,predict=forecasts,rules=rules,extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[572]=rules;previous.core.binding.retained_baseline(572);previous.metrics.old.rmse_comparison(572)
    for rule in rules:previous.metrics.old.benchmark_tables(572,rule)
    rows=[]
    for h in H:
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_572/CHANNELS.csv').set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).drop_duplicates().to_csv(ROOT/'proverka/NUMERICS_572.csv',index=False)
    print('PASS independent572 all forecasts/statistics/CHANNELS',flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--early-approved',action='store_true');arg.add_argument('--final-approved',action='store_true');args=arg.parse_args()
    assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid'
    assert ROOT.parents[2].name=='PhD_Vol_trading_gl3v_gibrid'
    assert hashlib.sha256((ROOT/'kartochki/K575_krug572.md').read_bytes()).hexdigest()=='2702a99f2b37390ccd9214fab6d94c56f6b715d6abd2706ee64d67c5577a4e62'
    assert args.early_approved != args.final_approved
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if EARLY_APPROVED:early()
    else:
        assert (ROOT/'proverka/VERDIKT_EARLY_572.md').exists()
        audit_final()
