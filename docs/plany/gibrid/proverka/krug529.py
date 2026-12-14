"""K532 independent verifier. Reuse earlier audit for K531 level and M17."""
from functools import lru_cache
from math import fsum
import argparse
import krug528 as prev
from krug528 import (np,pd,ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,INPUTS,compact519,
                     scale,decomposition)

EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_529'


def read_raw(end):
    prev.EARLY_APPROVED=EARLY_APPROVED
    prev.FINAL_APPROVED=FINAL_APPROVED
    return prev.read_raw(end)


def five(raw,q):
    b5=np.full(len(q),np.nan)
    for name,i in q.groupby('ticker').indices.items():
        d=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=d.date.searchsorted(q.date.iloc[i],side='left')
        keep=q.B.iloc[i].notna().to_numpy()
        assert (stop[keep]>=22).all()
        w=d.rv.to_numpy(float)[stop[keep,None]+np.arange(-5,0)]
        assert (np.isfinite(w)&(w>0)).all()
        b5[i[keep]]=w.mean(axis=1)
    return q.assign(B5=b5)


def projected(z,l,u):
    """Sweep by two independently sorted lists of frozen-side events."""
    if len(z)==0:return 1.
    assert np.isfinite([z,l,u]).all() and (z>=0).all() and (l>0).all() and (l<=u).all()
    knots=np.union1d(l,u)
    lower=np.r_[0.,knots]
    upper=np.r_[knots,np.inf]
    il=np.argsort(l,kind='stable')
    iu=np.argsort(u,kind='stable')
    # At (lower,upper), rows with l >= upper or u <= lower are fixed.
    left=np.searchsorted(l[il],lower,side='right')
    right=np.searchsorted(u[iu],lower,side='right')
    n=left-right
    def sums(v):return np.r_[0.,np.cumsum(v)]
    low=sums((z/l+np.log(l))[il[::-1]])[len(z)-left]
    high=sums((z/u+np.log(u))[iu])[right]
    free=sums(z[il])[left]-sums(z[iu])[right]
    free[n==0]=0.
    candidate=np.clip((free+17)/(n+17),lower,upper)
    value=low+high+(free+17)/candidate+(n+17)*np.log(candidate)
    # Reconstruct potential ties directly rather than rely on subtraction.
    scale=1+np.sum(z/l+abs(np.log(l))+abs(np.log(u)))
    margin=1e-10+16*np.finfo(float).eps*len(z)*scale
    shortlist=np.flatnonzero(value<=value.min()+margin)
    points=[]
    for j in shortlist:
        active=(l<=lower[j])&(u>=upper[j])
        assert active.sum()==n[j]
        b=np.clip((17+fsum(z[active]))/(17+n[j]),lower[j],upper[j])
        points.append(b)
    points=np.unique(points)
    best=candidate[value.argmin()]
    p0=np.clip(best,l,u)
    def change(b):
        p=np.clip(b,l,u)
        return fsum((z/p0)*((p0-p)/p)+np.log1p((p-p0)/p0))+17*((best-b)/(best*b)+np.log(b/best))
    delta=np.array([change(b) for b in points])
    assert np.isfinite(delta).all()
    return points[delta<=delta.min()+1e-10].min()


def limits(q,a):
    ix=pd.Index(TICKERS).get_indexer(q.ticker)
    assert (ix>=0).all()
    b=q.B.to_numpy()
    f=b*a[ix]
    b5=q.B5.to_numpy()
    return f,np.minimum(b,b5)/f,np.maximum(b,b5)/f


def fit(p,cutoff):
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    use&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    model={}
    for h in H:
        q=p[use&p.h.eq(h)]
        factors,n=scale(q)
        a=factors[:,3]
        f,l,u=limits(q,a)
        z=q.rv.to_numpy()/f
        b0=(z.sum()+17)/(len(z)+17)
        floor=z[l>1]
        bL=(floor.sum()+17*b0)/(len(floor)+17) if len(floor) else b0
        b63=projected(z,l,u)
        model[h]=a,n,(b0,bL,b63)
    return model


def predict(q,model):
    c=np.empty(len(q));d=c.copy()
    X=np.empty((len(q),3))
    unbounded=X.copy()
    flags=np.zeros((len(q),4),bool)
    for h,idx in q.groupby('h').indices.items():
        a,_,(b0,bL,b63)=model[h]
        f,l,u=limits(q.iloc[idx],a)
        b=np.tile([b0,b0,b63],(len(idx),1))
        b[l>1,1]=bL
        c[idx]=f
        d[idx]=f*np.clip(1.,l,u)
        X[idx]=f[:,None]*np.clip(b,l[:,None],u[:,None])
        unbounded[idx]=f[:,None]*b
        flags[idx,0]=l>1
        flags[idx,1:]=(b<l[:,None])|(b>u[:,None])
    return X,c,d,unbounded,flags


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];unbound=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=five(raw,control.pairs(raw))
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            for h in H:
                q=z.loc[z.h.eq(h)&z.rv.gt(0)]
                x,c,i,U,flags=predict(q,model)
                uv=pd.DataFrame(loss(q.rv.to_numpy()[:,None],U)).groupby(q.ticker.to_numpy()).mean().mean()
                for j,k in enumerate(K):
                    unbound.append(dict(branch=branch,block=block,h=h,k=k,loss=uv[j]))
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
                    for r,ticker in enumerate(TICKERS):
                        mask=q.ticker.eq(ticker).to_numpy()
                        b0,bL,b63=model[h][2]
                        for j,k in enumerate(K):
                            changed=int((abs(np.log(x[mask,j]/i[mask]))>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=model[h][1][r],
                                                   b0=b0,bL=bL,b63=b63,floor=int(flags[mask,0].sum()),
                                                   clipped=int(flags[mask,j+1].sum()),changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(unbound).to_csv(OUT/'unbounded.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_529/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,five(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_529/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=control.features(raw,query[['ticker','date','h']])
    q=five(raw,q)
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
def forecasts(period,h,n=529):
    assert FINAL_APPROVED and n==529
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H529_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_529/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_529/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[529]=rules
    previous.metrics.audit(529,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[529]=rules;previous.core.binding.retained_baseline(529);previous.metrics.old.rmse_comparison(529)
    for rule in rules:previous.metrics.old.benchmark_tables(529,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_529/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_529.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_529.csv',index=False)
    print('529 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
