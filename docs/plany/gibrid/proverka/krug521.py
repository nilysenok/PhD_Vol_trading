"""K524 independent verifier, only previous audit libraries."""
from pathlib import Path
import sys
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug513 as prior
from krug513 import ROOT,DATA,TICKERS,K,BAD,loss,load
import compact519
sys.path.insert(0,str(ROOT/'g006/checks/k517'))
import memory as control

OUT=ROOT/'proverka/early_521'
EARLY_APPROVED=False
FINAL_APPROVED=False
H=(1,5,22)
INPUTS=[]


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
    directory=ROOT/'proverka'
    ref=pd.read_csv(directory/('INPUTS_519.csv' if FINAL_APPROVED else 'early_519/INPUTS.csv')).set_index('end')
    row=ref.loc[end]
    assert row.sha256==sha and row.rows==len(raw)
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    return raw


def fit(p,cutoff):
    personal=control.fit(p,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[eligible,['ticker','h','x','B','tp','rv']].copy()
    z['R']=z.rv/z.B
    z['quarter']=z.tp.dt.to_period('Q')
    z['sign']=np.sign(z.x).astype(int)
    groups=['h','sign','quarter']
    common=z.groupby(groups).R.agg(['sum','size'])
    c=(common['sum']+22)/(common['size']+22)
    piece=z.groupby([*groups,'ticker']).R.agg(['sum','size']).join(c.rename('center'),on=groups)
    piece['rq']=(piece['sum']+22*piece.center)/(piece['size']+22)
    reg=piece.groupby(['ticker','h','sign']).rq.agg(['max','size'])
    upper=reg.loc[reg['size']>=2,'max'].to_dict()
    bands={}
    for key,sub in z.groupby(['ticker','h','sign']):
        v=np.sort(sub.R.to_numpy())
        n=len(v)
        if n>=22:
            bands[key]=(min(1.,v[(n-1)//4]),max(1.,v[(3*n-1)//4]))
    return personal,upper,bands


def project(F,B):
    values=F.copy()
    D=F/B[:,None]-1.
    eligible=np.isfinite(D).all(axis=1)&(D[:,0]>=D[:,1])&(D[:,1]>=D[:,2])&(D[:,2]>0.)
    rows=np.flatnonzero(eligible)
    if len(rows):
        logs=np.log(D[rows])
        # Projection on the boundary via ordinary least squares in the horizon.
        violation=21*logs[:,1]-17*logs[:,0]-4*logs[:,2]>0
        ix=rows[violation]
        u=logs[violation]
        t=np.array(H,float)
        t-=np.mean(t)
        slope=np.sum(u*t,axis=1)/(t@t)
        d=u.mean(axis=1)[:,None]+slope[:,None]*t
        assert (slope<=1e-12).all()
        values[ix]=B[ix,None]*(1+np.exp(d))
    return values,eligible


def predict(q,model):
    personal,upper,bands=model
    V=control.predict(q,personal)[0][:,1]
    X=np.repeat(V[:,None],3,axis=1)
    avail=np.zeros_like(X,dtype=bool)
    low=np.full(len(q),np.nan)
    high=low.copy()
    B=q.B.to_numpy()
    keys=zip(q.ticker,q.h,np.sign(q.x.to_numpy()))
    valid=np.isfinite(V)
    for i,key in enumerate(keys):
        if not valid[i]:
            continue
        if key in upper:
            avail[i,0]=True
            if V[i]<B[i]:
                X[i,0]=max(V[i],B[i]*min(upper[key],1.))
        if key in bands:
            avail[i,1]=True
            lo,hi=bands[key]
            low[i],high[i]=B[i]*lo,B[i]*hi
            X[i,1]=max(low[i],min(V[i],high[i]))
    # Every requested row supplies B and x for all three horizons.
    all_values=np.column_stack([control.predict(q.assign(h=h),personal)[0][:,1] for h in H])
    ix=np.arange(len(q)),pd.Index(H).get_indexer(q.h)
    assert (ix[1]>=0).all()
    np.testing.assert_array_equal(all_values[ix],V)
    projection,eligible=project(all_values,B)
    X[:,2]=projection[ix]
    avail[:,2]=eligible
    assert np.isfinite(X[valid]).all() and (X[valid]>0).all()
    return X,V,avail,low,high


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=control.pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            X,V,ok,lo,hi=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                change=np.log(X[:,j]/V)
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
                            idx=(q.ticker.eq(ticker)&q.h.eq(h)&q.rv.gt(0)).to_numpy()&ok[:,j]
                            up=int((change[idx]>1e-12).sum())
                            down=int((change[idx]<-1e-12).sum())
                            y=q.rv.to_numpy()
                            covered=int(((lo<=y)&(y<=hi)&idx).sum()) if k==22 else -1
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,
                                                    available=int(idx.sum()),changed=up+down,up=up,down=down,covered=covered))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_521/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,control.pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_521/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=control.features(raw,query[['ticker','date','h']])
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
def forecasts(period,h,n=521):
    assert FINAL_APPROVED and n==521
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H521_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_521/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_521/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[521]=rules
    previous.metrics.audit(521,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[521]=rules;previous.core.binding.retained_baseline(521);previous.metrics.old.rmse_comparison(521)
    for rule in rules:previous.metrics.old.benchmark_tables(521,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_521/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_521.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_521.csv',index=False)
    print('521 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
