"""K536. Independent replay with previous K533 controls and inputs."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug530 as prior
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS

OUT=ROOT/'proverka/early_533'
EARLY_APPROVED=False
FINAL_APPROVED=False



def mark(m):
    j=np.full(len(m),2,dtype=int)
    if len(m)>=23:
        w=np.lib.stride_tricks.sliding_window_view(m,23)
        i=np.flatnonzero(np.isfinite(w).all(axis=1))
        boundary=np.sort(w[i,:22],axis=1)[:,-2]
        j[22+i]=(w[i,22]>boundary).astype(int)
    prev=np.r_[2,j[:-1]]
    cls=np.where(j==1,1+prev,2*j)
    return j,cls


def enrich(raw):
    labels=np.empty(len(raw),int)
    phase=labels.copy()
    for name,i in raw.groupby('ticker').indices.items():
        z=raw.iloc[i]
        assert z.date.is_monotonic_increasing and z.date.is_unique
        labels[i],phase[i]=mark(z.P22.to_numpy())
    return raw.assign(J=labels,phase=phase)


def read_raw(end):
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    idx=['end','ticker']
    refs=pd.read_csv(ROOT/'deep_530/sources.csv')
    got=pd.DataFrame(BARS)
    pd.testing.assert_frame_equal(got[got.end.eq(end)].set_index(idx).sort_index(),
                                  refs[refs.end.eq(end)].set_index(idx).sort_index(),check_exact=True)
    return enrich(raw)


def attach(raw,query):
    q=prior.attach(raw,query)
    j=np.full(len(q),2,int)
    for name,i in query.groupby('ticker').indices.items():
        z=raw[raw.ticker.eq(name)]
        stop=z.date.searchsorted(query.iloc[i].date,side='left')
        keep=stop>0
        j[i[keep]]=z.J.to_numpy()[stop[keep]-1]
    return q.assign(cell=j*2+(q.fast.to_numpy()>0).astype(int))


def pairs(raw):
    x=attach(raw,control.pairs(raw))
    source=raw[['ticker','date','J','phase']].rename(columns={'date':'tp'})
    p=x.merge(source,on=['ticker','tp'],how='left',validate='many_to_one')
    assert len(x)==len(p) and p.phase.notna().all()
    return p


def groups(j,cls,r,prior_mass):
    k=len(prior_mass)
    n=np.bincount(j*k+cls,minlength=6*k).reshape(6,k)
    s=np.bincount(j*k+cls,weights=r,minlength=6*k).reshape(6,k)
    t=s.sum(axis=0)
    N=n.sum(axis=0)
    a=(r.sum()+22)/(len(r)+22)
    d=(s.sum(axis=1)+22*a)/(n.sum(axis=1)+22)
    q=(N+np.asarray(prior_mass))/(len(r)+3)
    p=(n+22*q)/(n.sum(axis=1,keepdims=True)+22)
    u=(t+22*a)/(N+22)
    v=(s+22*u)/(n+22)
    valid=n.sum(axis=1)>0
    empirical=np.divide(s,n,out=np.zeros_like(s,dtype=float),where=n>0)
    avg=np.sum(empirical*n,axis=1)[valid]/n.sum(axis=1)[valid]
    np.testing.assert_allclose(avg,s.sum(axis=1)[valid]/n.sum(axis=1)[valid],rtol=1e-13)
    np.testing.assert_allclose(p.sum(axis=1),1.,atol=1e-14,rtol=1e-14)
    return d,q,p,u,v


def table(c,j,phase,r):
    d,q,p,u,v=groups(c,j,r,[1,1,1])
    other,q5,p5,_,v5=groups(c,phase,r,[1,1/3,1/3,1/3,1])
    np.testing.assert_allclose(d,other,rtol=1e-13)
    np.testing.assert_allclose(p[:,1],p5[:,1:4].sum(axis=1),rtol=1e-13)
    np.testing.assert_allclose(q[1],q5[1:4].sum(),rtol=1e-13)
    a=np.sum(p*u,axis=1)
    b=np.sum(p*v,axis=1)
    t=np.sum(p5*v5,axis=1)
    m5=np.sum((p5*v5)[:,1:4],axis=1)/p5[:,1:4].sum(axis=1)
    return np.column_stack([d,a,b,t,p[:,1]/(p[:,0]+p[:,1]),
        np.full(6,q[1]/(q[0]+q[1])),np.full(6,u[1]),v[:,1],m5])


def fit(p,cutoff):
    base=prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    c=prior.predict(z,base)[0][:,1]
    r=z.rv.to_numpy()/c
    ix=z.cell.to_numpy()
    j=z.J.to_numpy()
    phase=z.phase.to_numpy()
    info=np.empty((3,17,6,9))
    totals=np.zeros((3,17,3),int)
    indices=z.groupby(['h','ticker']).indices
    for a,h in enumerate(H):
        for b,name in enumerate(TICKERS):
            rows=indices.get((h,name),np.array([],int))
            info[a,b]=table(ix[rows],j[rows],phase[rows],r[rows])
            totals[a,b]=len(rows),sum(j[rows]==1),sum(j[rows]!=2)
    assert np.isfinite(info).all() and (info>0).all()
    return base,info,totals


def predict(q,model):
    base,info,_=model
    c=prior.predict(q,base)[0][:,1]
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker),q.cell.to_numpy()
    m=info[idx]
    d=m[:,0]*c
    v=m[:,1:4]*c[:,None]
    return v,c,d,m[:,4:],np.log(v/d[:,None])


def events(q,meta,c,d,v):
    y=q.rv.to_numpy()
    j=q.J.to_numpy()
    known=j!=2
    event=j==1
    e=meta[:,0]
    alerts=known&(e>=.2)
    false=alerts&~event
    severity=(y/c)[event,None]
    mae=abs(meta[event,2:]-severity).mean(axis=0) if event.any() else np.full(3,np.nan)
    return dict(n=len(q),known=int(known.sum()),events=int(event.sum()),dates=q.loc[event,'tp'].nunique(),
                continued=int(q.phase.eq(2).sum()),brier=np.mean((e[known]-event[known])**2),
                brier0=np.mean((meta[known,1]-event[known])**2),alerts=int(alerts.sum()),false=int(false.sum()),
                cost=(loss(y[false],v[false,1])-loss(y[false],d[false])).sum()/len(q),
                mae5=mae[0],mae22=mae[1],mae63=mae[2])


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];ev=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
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
                        control=common,v0=common,diagonal=personal))
                if block==str(year):
                    for j,rule in enumerate(['C','I','P5','P22','P63']):
                        out=decomposition(q,rates[:,j+1])
                        np.testing.assert_allclose(out['total'],[common,personal,*m][j],rtol=1e-13,atol=1e-14)
                        parts.append(dict(branch=branch,h=h,rule=rule,**out))
                    ev.append(dict(branch=branch,h=h,**events(q,ok,c,i,x)))
                    for r,ticker in enumerate(TICKERS):
                        n,num,known=model[2][H.index(h),r]
                        for j,k in enumerate(K):
                            use=q.ticker.eq(ticker).to_numpy()
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=n,
                                                   events=num,known=known,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(ev).to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(BARS).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_533/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_533/REZ.csv').is_file()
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
def forecasts(period,h,n=533):
    assert FINAL_APPROVED and n==533
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H533_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_533/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_533/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[533]=rules
    previous.metrics.audit(533,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[533]=rules;previous.core.binding.retained_baseline(533);previous.metrics.old.rmse_comparison(533)
    for rule in rules:previous.metrics.old.benchmark_tables(533,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_533/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_533.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_533.csv',index=False)
    pd.DataFrame(BARS).to_csv(ROOT/'proverka/SOURCES_533.csv',index=False)
    print('533 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
