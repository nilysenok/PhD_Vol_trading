"""K530. Independent verifier based only on previously verified P22."""
from functools import lru_cache
import argparse
import compact519
import krug525 as prev
from krug525 import (np,pd,ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,prior,regress,gamma,
                     INPUTS,queries,pairs,inputs)

EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_527'


def read_raw(end):
    prev.EARLY_APPROVED=EARLY_APPROVED
    prev.FINAL_APPROVED=FINAL_APPROVED
    return prev.read_raw(end)


def influence(z,r,b,quarters):
    _,q=np.unique(quarters,return_inverse=True)
    y=r*np.exp(-b*z)
    s=np.bincount(q,weights=z*(1-y))
    a=np.bincount(q,weights=z*z*y)
    A=a.sum()
    # Sum on both sides to avoid cancellation when one quarter dominates.
    others=np.r_[0,np.cumsum(a[:-1])]+np.r_[np.cumsum(a[:0:-1])[::-1],0]
    change=s/(22+others)
    v=(len(a)-1)*np.var(change)
    if abs(b)>=1 or len(a)<3 or b*b+v<=1e-12:
        return change,0.
    return change,A/(A+22)*b*b/(b*b+v)


def priors(b,eligible,w,i,h):
    if not eligible[i,h]:
        return np.zeros(4)
    other=np.arange(3)!=h
    ok=eligible[:,other].all(axis=1)
    direct=b[i,other].mean() if ok[i] else 0.
    j=np.flatnonzero(eligible[:,h]&(np.arange(len(b))!=i))
    if not len(j):
        return np.array([0.,direct,0.,0.])
    slopes=b[j,h]
    equal=slopes.mean()
    neighbor=equal
    if ok[i] and ok[j].all():
        weights=1/(1+22*np.sum((b[j][:,other]-b[i,other])**2,axis=1))
        neighbor=np.average(slopes,weights=weights)
    weights=w[j,h]
    stable=np.average(slopes,weights=weights) if weights.sum()>1e-12 else 0.
    return np.array([neighbor,direct,stable,equal])


def estimate(z,r,m):
    def score(b):
        return np.sum(z*(1-r*np.exp(-b*z)))+22*(b-m)
    if score(-1.)>=0:return -1.
    if score(1.)<=0:return 1.
    lo,hi=-1.,1.
    for _ in range(54):
        g=(lo+hi)/2
        if score(g)>0:hi=g
        else:lo=g
    return (lo+hi)/2


def fit(p,cutoff):
    personal=control.fit(p,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    zb=p.loc[eligible].copy()
    zb['r']=zb.rv.to_numpy()/control.predict(zb,personal)[0][:,1]
    grouped=zb.groupby(['ticker','h'],sort=False).indices
    b=np.zeros((17,3))
    ok=np.zeros_like(b,dtype=bool)
    weights=np.zeros_like(b)
    tasks={}
    for i,name in enumerate(TICKERS):
        for j,h in enumerate(H):
            q=zb.iloc[grouped.get((name,h),[])]
            x,r,a=(q[c].to_numpy() for c in ('x','r','runs'))
            assert np.isfinite(a).all()
            intercept,slope=regress(x,a,r)
            z=a-intercept-slope*x
            b[i,j]=gamma(z,r)
            tasks[i,j]=z,r,intercept,slope
            ok[i,j]=len(x)>=22 and r.sum()>0 and np.sum(r*z*z)>1e-12
            if ok[i,j]:
                _,weights[i,j]=influence(z,r,b[i,j],q.tp.dt.to_period('Q').array.asi8)
    result={}
    for (i,j),(z,r,intercept,slope) in tasks.items():
        means=priors(b,ok,weights,i,j)
        fitted=np.array([estimate(z,r,m) if ok[i,j] else b[i,j] for m in means])
        result[TICKERS[i],H[j]]=intercept,slope,b[i,j],len(r),means,fitted
    return personal,result


def predict(q,model):
    personal,coef=model
    V=control.predict(q,personal)[0][:,1]
    out=np.tile(V[:,None],5)
    for k,ix in q.groupby(['ticker','h'],sort=False).indices.items():
        a,s,b,_,_,g=coef[k]
        part=q.iloc[ix]
        z=part.runs.to_numpy()-a-s*part.x.to_numpy()
        out[ix]*=np.exp(np.outer(z,np.r_[g,b]))
    known=out[q.B.notna()]
    assert np.isfinite(known).all() and (known>0).all()
    return out[:,:3],out[:,4],V,out[:,3]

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
            X,V,q['V0'],q['D']=predict(q,model)
            changed=np.abs(np.log(X/V[:,None]))>1e-12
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
                                     delta=estimate-base,control=score('V'),v0=score('V0'),diagonal=score('D')))
                    if block==str(year):
                        for ticker in TICKERS:
                            idx=(q.ticker.eq(ticker)&q.h.eq(h)&q.rv.gt(0)).to_numpy()
                            _,_,b,n,m,g=model[1][ticker,h]
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,gamma=g[j],n=n,prior=m[j],initial=b,
                                                    equal=g[3],changed=int(changed[idx,j].sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)


    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_527/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    profiles=inputs(raw,end)
    return raw,(pairs(raw,profiles),profiles)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_527/REZ.csv').is_file()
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
def forecasts(period,h,n=527):
    assert FINAL_APPROVED and n==527
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H527_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_527/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_527/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[527]=rules
    previous.metrics.audit(527,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[527]=rules;previous.core.binding.retained_baseline(527);previous.metrics.old.rmse_comparison(527)
    for rule in rules:previous.metrics.old.benchmark_tables(527,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_527/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_527.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_527.csv',index=False)
    print('527 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
