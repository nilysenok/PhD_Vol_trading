"""K547. Independent donor-day fit and replay."""
import math
import krug543 as edge
from krug543 import (ROOT, DATA, TICKERS, H, K, BAD, loss, load, control, compact519, INPUTS,
    decomposition, CLOCK_SOURCES, prior, np, pd, argparse, lru_cache, W, EPISODES,
    CLOCKS, attach, projection, project, estimate, apply, episode_weights, construct, SUPPORT)
EARLY_APPROVED=False
FINAL_APPROVED=False
OUT=ROOT/'proverka/early_544'


def read_raw(end):
    edge.EARLY_APPROVED=EARLY_APPROVED
    edge.FINAL_APPROVED=FINAL_APPROVED
    return edge.read_raw(end)


def solve(v,r,w,center=0.):
    mask=(w>0)&(v!=0.)
    if not mask.any():return center
    a=v[mask];b=r[mask];c=w[mask]*a
    def grad(x):return np.sum(c*(1-b*np.exp(-x*a)))+22*(x-center)
    if grad(-1)>=0:return -1.
    if grad(1)<=0:return 1.
    left=-1.;right=1.
    for _ in range(54):
        g=.5*(left+right)
        if grad(g)>0:right=g
        else:left=g
    return .5*(left+right)


def prepare(h,i,tp,v,r,width,episode):
    # one money-time cell per realized date, horizon and instrument
    d,inv=np.unique(tp,return_inverse=True)
    loc=inv,h,i
    R=np.full((len(d),3,17),np.nan);V=np.zeros_like(R)
    R[loc]=r;V[loc]=v
    assert np.isfinite(R).sum()==len(r)
    count=np.ones((3,17,3))
    np.add.at(count,(h,i,np.where(width<1,0,np.where(episode<0,1,2))),1.)
    profile=np.sqrt(count/count.sum(axis=2,keepdims=True))
    return R,V,profile@profile.transpose(0,2,1)


def subset(R,V,affinity,i,j):
    others=np.arange(17)!=i
    r=R[:,:,others];v=V[:,:,others]
    if j is not None:
        r=r[:,j:j+1];v=v[:,j:j+1]
    eligible=np.isfinite(r).all(axis=1)
    weights=eligible.astype(float)
    if j is not None and affinity is not None:
        weights*=affinity[j,i,others]
    enough=eligible.sum(axis=1)>=2
    weights=weights[enough]
    weights/=weights.sum(axis=1,keepdims=True)
    r=np.where(eligible[enough,None,:],r[enough],0)
    mean=(r*weights[:,None,:]).sum(axis=2)
    include=(mean>0).all(axis=1)
    vals=v[enough][include]
    ratios=r[include]/mean[include,:,None]
    mass=np.broadcast_to(weights[include,None,:]/vals.shape[1],vals.shape)
    use=mass>0
    return vals[use],ratios[use],mass[use],int(include.sum())


def transfer(R,V,affinity):
    centers=np.zeros((3,17,3));days=np.zeros_like(centers,dtype=int)
    for i in range(17):
        for k in range(3):
            for j in (range(3) if k!=2 else (None,)):
                x,y,w,n=subset(R,V,affinity if k==1 else None,i,j)
                idx=slice(None) if j is None else j
                days[idx,i,k]=n
                if n>=22:centers[idx,i,k]=solve(x,y,w)
    return centers,days


def fit(p,cutoff):
    base=prior.prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    C=prior.prior.predict(z,base)[0][:,1]
    width=np.zeros((3,17,7))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        width[H.index(h),TICKERS.index(name)]=estimate(z[['fast','P22']].to_numpy()[i],z.breadth.to_numpy()[i],z.rv.to_numpy()[i]/C[i])
    correction,_=apply(z,width,['fast','P22'],'breadth')
    r=z.rv.to_numpy()/(C*np.exp(correction))
    projections=np.zeros((3,17,2*len(W)+4));slopes=np.zeros((3,17,3));episodes=np.zeros((3,17),int);days=np.zeros(3,int)
    known=np.isfinite(z[W].to_numpy()).all(axis=1)&np.isfinite(z.a)
    complete=z.loc[known];rr=r[known]
    for (h,name),i in complete.groupby(['h','ticker']).indices.items():
        projections[H.index(h),TICKERS.index(name)]=projection(complete[W].to_numpy()[i],complete.a.to_numpy()[i])
    idx=pd.Index(H).get_indexer(complete.h),pd.Index(TICKERS).get_indexer(complete.ticker)
    v,_=project(complete[W].to_numpy(),complete.a.to_numpy(),projections[idx])

    R,V,aff=prepare(*idx,complete.tp.to_numpy(),v,rr,complete.breadth.to_numpy(),complete.episode.to_numpy())
    centers,days=transfer(R,V,aff)
    for (h,name),i in complete.groupby(['h','ticker']).indices.items():
        j=H.index(h);k=TICKERS.index(name)
        w,n=episode_weights(complete.episode.to_numpy()[i]);episodes[j,k]=n
        if projections[j,k,-1]:
            for s in range(3):slopes[j,k,s]=solve(v[i],rr[i],w,centers[j,k,s])
    return base,width,projections,slopes,days,episodes,centers


def predict(q,model,placebo=False):
    base,width,projections,slopes,days,episodes,centers=model
    C=prior.prior.predict(q,base)[0][:,1]
    beta,_=apply(q,width,['fast','P22'],'breadth')
    D=C*np.exp(beta)
    idx=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    v,ok=project(q[W].to_numpy(),q.a.to_numpy(),projections[idx])
    ready=np.repeat((ok&q.episode.ge(0).to_numpy())[:,None],3,axis=1)
    if placebo:
        assert EARLY_APPROVED and not FINAL_APPROVED
        slopes=np.stack([np.delete(slopes,k,axis=1).mean(axis=1) for k in range(17)],axis=1)
    change=np.where(ready,slopes[idx]*v[:,None],0.)
    return D[:,None]*np.exp(change),C,D,ready,change


def compare_shift(a,b,r):
    a,b,r=(v.astype(np.longdouble) for v in (a,b,r))
    return r*np.exp(-b)*np.expm1(b-a)+(a-b)


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];placebos=[];counts=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=attach(raw,control.pairs(raw))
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
                    fake,_,_,_,delta=predict(q,model,True)
                    assert q.episode.lt(0).all() or (q.episode[q.episode.ge(0)]<q.date[q.episode.ge(0)].astype('datetime64[ns]').astype('int64')).all()
                    for j,k in enumerate(K):
                        shift=compare_shift(change[:,j],delta[:,j],q.rv.to_numpy()/i)
                        active=0;better=0
                        for name,ids in q.groupby('ticker').indices.items():
                            diff=math.fsum(shift[ids])/len(ids)
                            active+=int(np.any(change[ids,j]!=delta[ids,j]));better+=int(diff<0)
                            counts.append(dict(branch=branch,h=h,k=k,ticker=name,diff=diff,changed=int(np.any(change[ids,j]!=delta[ids,j]))))
                        other=decomposition(q,fake[:,j]);own=decomposition(q,x[:,j])
                        placebos.append(dict(branch=branch,h=h,k=k,n=len(q),own=m[j],other=other['total'],personal=own['personal'],other_personal=other['personal'],better=better))
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            info=model[2][H.index(h),r]
                            n=info[0];scale=info[-2];g=model[3][H.index(h),r,j]
                            use=q.ticker.eq(ticker).to_numpy()
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                days=int(model[4][H.index(h),r,j]),prior=model[6][H.index(h),r,j],episodes=int(model[5][H.index(h),r]),scale=scale,gamma=g,
                                available=int(ok[use,j].sum()),changed=int((abs(change[use,j])>1e-12).sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(placebos).to_csv(OUT/'transfer.csv',index=False)
    pd.DataFrame(counts).to_csv(OUT/'increments.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(SUPPORT).to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_544/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,attach(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_544/REZ.csv').is_file()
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
def forecasts(period,h,n=544):
    assert FINAL_APPROVED and n==544
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H544_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_544/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_544/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[544]=rules
    previous.metrics.audit(544,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[544]=rules;previous.core.binding.retained_baseline(544);previous.metrics.old.rmse_comparison(544)
    for rule in rules:previous.metrics.old.benchmark_tables(544,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_544/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_544.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_544.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_544.csv',index=False)
    print('544 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
