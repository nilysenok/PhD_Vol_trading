"""K528 verifier independent of executor. Earlier independent K521/K522 tools."""
import numpy as np
import pandas as pd
import argparse
import compact519
import krug518 as old
from krug518 import ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,prior,regress,gamma
from krug519 import digest
from functools import lru_cache

OUT=ROOT/'proverka/early_525'
EARLY_APPROVED=False
FINAL_APPROVED=False
INPUTS=[]
FIELD=['shift','runs','shared']


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert end in ('2016-12-31','2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=digest(raw)
    ref=pd.read_csv(ROOT/'g006/checks/a522/inputs.csv')
    matches=ref[ref.end.eq(end)]
    assert len(matches)==17 and set(matches.ticker)==set(TICKERS) and matches.panel_sha256.eq(sha).all()
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    return raw


def standardize(rv):
    left,right=np.split(np.log(rv),2,axis=1)
    mu=np.mean(left,axis=1)
    same=np.ptp(rv[:,:11],axis=1)==0
    mu[same]=left[same,0]
    sigma=np.sqrt((1+np.sum((left-mu[:,None])**2,axis=1))/12)
    return (right-mu[:,None])/sigma[:,None]


def filter_means(u):
    v=np.vstack((np.zeros((1,11)),np.triu(np.ones((11,11))),np.eye(11)))
    var=1/(1+(v*v).sum(axis=1))
    score=np.einsum('ij,kj->ik',u,v)
    assert np.isfinite(score).all()
    logw=0.5*(score**2*var+np.log(var))
    logw[:,0]+=np.log(11.)
    w=np.exp(logw-logw.max(axis=1,keepdims=True))
    w/=w.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(w.sum(axis=1),1.,rtol=0,atol=2e-15)
    return w,(w*var*score)[:,1:12]


def runs(u):
    pos=u>0
    p=pos.mean(axis=1)
    flips=np.count_nonzero(pos[:,1:]!=pos[:,:-1],axis=1)
    return (2*p-1)*(22*p*(1-p)-flips)/10


def inputs(raw,end=None):
    assert not raw.duplicated(['ticker','date']).any()
    windows=np.lib.stride_tricks.sliding_window_view
    frames=[]
    for ticker,block in raw.groupby('ticker'):
        b=block.sort_values('date')
        if len(b)<22:continue
        y=b.rv.to_numpy(float).copy()
        if ticker=='IRAO': y[b.date.eq(BAD)]=np.nan
        rv=windows(y,22)
        ok=np.all(np.isfinite(rv)&(rv>0),axis=1)
        if not ok.any():continue
        path=windows(b.date.to_numpy(),11)[11:][ok]
        frames.append((ticker,path,standardize(rv[ok])))
    if not frames:
        return pd.DataFrame(columns=['ticker','d',*FIELD]).set_index(['ticker','d'])
    tick=np.concatenate([np.repeat(name,len(u)) for name,_,u in frames])
    paths=np.vstack([path for _,path,_ in frames])
    u=np.vstack([u for _,_,u in frames])
    w,m=filter_means(u)
    shared=np.full(len(paths),np.nan)
    _,inv,counts=np.unique(paths,axis=0,return_inverse=True,return_counts=True)
    inv=inv.ravel()
    assert counts.max()<=17
    ix=np.flatnonzero(counts[inv]==17)
    grid=ix[np.argsort(inv[ix],kind='stable')].reshape(-1,17)
    assert (inv[grid]==inv[grid[:,0],None]).all()
    probabilities=w[grid,1:12]
    for j in range(17):
        q=np.delete(probabilities,j,axis=1).mean(axis=1)
        shared[grid[:,j]]=((q-q.mean(axis=1,keepdims=True))*m[grid[:,j]]).sum(axis=1)
    return pd.DataFrame(dict(ticker=tick,d=paths[:,-1],shift=m.sum(axis=1),runs=runs(u),shared=shared)).set_index(['ticker','d'])


def queries(raw,request,profile_table):
    q=old.queries(raw,request,None)
    key=pd.MultiIndex.from_arrays([q.ticker,q.d])
    q[FIELD]=profile_table.reindex(key).to_numpy(float)
    np.testing.assert_array_equal(q.B.notna(),q['shift'].notna())
    return q


def pairs(raw,profile_table):
    p=control.pairs(raw)
    q=queries(raw,p[['ticker','date']],profile_table)
    np.testing.assert_allclose(q.x,p.x,rtol=0,atol=0,equal_nan=True)
    p[FIELD]=q[FIELD]
    return p


def signals(q):
    return q[FIELD].to_numpy(float)

def fit(p,cutoff):
    personal=control.fit(p,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[eligible].copy()
    z['r']=z.rv.to_numpy()/control.predict(z,personal)[0][:,1]
    result={}
    for ticker in TICKERS:
        for h in H:
            q=z.loc[z.ticker.eq(ticker)&z.h.eq(h)]
            for k,v in zip(K,signals(q).T):
                ok=np.isfinite(v)
                x=q.x.to_numpy()[ok]
                r=q.r.to_numpy()[ok]
                a,b=regress(x,v[ok],r)
                g=gamma(v[ok]-a-b*x,r)
                result[ticker,h,k]=(a,b,g,len(x))
    return personal,None,result


def predict(q,model):
    personal,_,coef=model
    V=control.predict(q,personal)[0][:,1]
    X=np.repeat(V[:,None],3,axis=1)
    avail=np.zeros_like(X,dtype=bool)
    change=np.zeros_like(X,dtype=bool)
    for (ticker,h),ix in q.groupby(['ticker','h'],sort=False).indices.items():
        part=q.iloc[ix]
        m=signals(part)
        for j,k in enumerate(K):
            a,b,g,_=coef[ticker,h,k]
            v=m[:,j]
            ok=np.isfinite(v)&np.isfinite(V[ix])
            dz=g*(v[ok]-a-b*part.x.to_numpy()[ok])
            X[ix[ok],j]*=np.exp(dz)
            avail[ix[ok],j]=True
            change[ix[ok],j]=np.abs(dz)>1e-12
    return X,V,avail,change

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw,inputs(raw,f'{year}-12-31'))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            X,V,ok,changed=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                for h in H:
                    x=q.loc[q.h.eq(h)&q.rv.gt(0)]
                    assert (x.estimate>0).all()
                    def score(name):
                        return x.assign(loss=loss(x.rv,x[name])).groupby('ticker').loss.mean().mean()
                    base=score('B');estimate=score('estimate')
                    rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(x),names=x.ticker.nunique(),
                                     zeros=int((q.h.eq(h)&q.rv.eq(0)).sum()),base=base,model=estimate,
                                     delta=estimate-base,control=score('V')))
                    if block==str(year):
                        for ticker in TICKERS:
                            idx=(q.ticker.eq(ticker)&q.h.eq(h)&q.rv.gt(0)).to_numpy()
                            _,_,g,n=model[2][ticker,h,k]
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,gamma=g,n=n,
                                                    available=int(ok[idx,j].sum()),changed=int(changed[idx,j].sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)


    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_525/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    profiles=inputs(raw,end)
    return raw,(pairs(raw,profiles),profiles)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_525/REZ.csv').is_file()
    return fit(final_history(period)[1][0],cutoff)


def levels(raw,p,query,U,period):
    q=queries(raw,query[['ticker','date','h']],p[1])
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_,_,_=predict(q.iloc[idx],registered_model(period,cutoff))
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
def forecasts(period,h,n=525):
    assert FINAL_APPROVED and n==525
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H525_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_525/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_525/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[525]=rules
    previous.metrics.audit(525,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[525]=rules;previous.core.binding.retained_baseline(525);previous.metrics.old.rmse_comparison(525)
    for rule in rules:previous.metrics.old.benchmark_tables(525,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_525/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_525.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_525.csv',index=False)
    print('525 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
