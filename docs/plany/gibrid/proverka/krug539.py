"""K542. Independent state reconstruction and matrix propagation."""
from krug538 import (ROOT, DATA, TICKERS, K, H, BAD, loss, load, control,
    compact519, INPUTS, decomposition, CLOCK_SOURCES, prior, np, pd, argparse, lru_cache)
import krug538 as clock
OUT=ROOT/'proverka/early_539'
EARLY_APPROVED=False
FINAL_APPROVED=False


def phases(w,s):
    prev=pd.Series(s).shift(1).rolling(22,min_periods=11).median().to_numpy()
    return np.where(np.isfinite(s)&np.isfinite(prev),s>prev,np.nan)


def codes(a,w):
    n=a.notna().sum(axis=1).to_numpy()[:,None]-a.notna().to_numpy(dtype=int)
    votes=a.sum(axis=1).to_numpy()[:,None]-a.fillna(0.).to_numpy()
    group=pd.DataFrame(np.where(n>=2,2*votes>n,np.nan),index=a.index,columns=a.columns)
    out={}
    for name in a.columns:
        j=w[name].index
        g=group[name].loc[j]
        own=a[name].loc[j]
        local=(w[name]<0)&(own==1)
        z=np.select([own.isna()|w[name].isna()|g.isna()|g.shift().isna(),
                    (g==1)&(g.shift()==0),g==1,local&(g.shift()==1),local],[5,1,2,3,4],0)
        out[name]=(j,z)
    return out


def states(raw,profiles):
    w={};a={}
    for name,t in raw.groupby('ticker'):
        index=pd.DatetimeIndex(t.date)
        assert index.is_unique and index.is_monotonic_increasing
        x=profiles[name]
        w[name]=pd.Series(x[:,0],index=index)
        a[name]=pd.Series(phases(x[:,0],x[:,1]),index=index)
    return codes(pd.DataFrame(a),w)


def read_raw(end):
    clock.EARLY_APPROVED=EARLY_APPROVED
    clock.FINAL_APPROVED=FINAL_APPROVED
    raw=clock.read_raw(end)
    return raw,states(raw,clock.PROFILES[id(raw)])


def attach(raw,query,seq,training=False):
    f=prior.prior.attach(raw,query)
    orig=np.full(len(f),5);future=orig.copy()
    for name,ids in f.groupby('ticker').indices.items():
        d,z=seq[name]
        p=d.searchsorted(f.date.iloc[ids],side='left')
        m=p>0
        orig[ids[m]]=z[p[m]-1]
        if training:
            target=f.tp.iloc[ids]
            pos=d.get_indexer(target)
            ok=target.notna().to_numpy()&f.h.iloc[ids].gt(0).to_numpy()
            np.testing.assert_array_equal(pos[ok],p[ok]+f.h.iloc[ids].to_numpy()[ok])
            future[ids[ok]]=z[pos[ok]]
    f['origin']=orig
    if training:f['zt']=future
    return f


def chain(z,gap):
    n=np.zeros((6,6),int)
    np.add.at(n,(z[:-gap],z[gap:]),1)
    assert n.sum()==max(0,len(z)-gap)
    prior_mass=(1+n.sum(0))/(6+n.sum())
    P=(n+22*prior_mass)/(22+n.sum(1,keepdims=True))
    assert np.all(P>0) and np.max(np.abs(P.sum(axis=1)-1))<1e-14
    return P


def power(T,h):
    res=T.copy()
    for i in range(h):res=res@T
    assert np.max(np.abs(res.sum(axis=1)-1))<1e-13
    return res


def scale(y,z):
    a=(22+y.sum())/(22+len(y))
    out=[]
    for j in (1,2,3):
        m=z==j
        u=[(y[b].sum()+22*a)/(b.sum()+22) for b in (~m,m)]
        out.append([len(y),m.sum(),a,(1+m.sum())/(2+len(y)),*u])
    return np.array(out)


def fit(p,cutoff,seq,direct=False):
    base=prior.prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    c=prior.prior.predict(z,base)[0][:,1]
    y=z.rv.to_numpy()/c
    ix=z.groupby(['h','ticker']).indices
    params=np.empty((3,17,3,6))
    pred=np.empty((3,17,6,3));alt=np.full_like(pred,np.nan)
    for r,name in enumerate(TICKERS):
        dates,path=seq[name]
        path=path[dates<cutoff]
        T=chain(path,1)
        for j,h in enumerate(H):
            pred[j,r]=power(T,h)[:,1:4]
            if direct:alt[j,r]=chain(path,h+1)[:,1:4]
            i=ix.get((h,name),np.array([],int))
            params[j,r]=scale(y[i],z.zt.to_numpy()[i])
    return base,params,pred,alt


def adjust(q,p,u,v):
    return 1+(p-q)*(v-u)/((1-q)*u+q*v)


def predict(q,model):
    base,params,T,R=model
    c=prior.prior.predict(q,base)[0][:,1]
    ix=pd.Index(H).get_indexer(q.h),pd.Index(TICKERS).get_indexer(q.ticker)
    _,_,a,b,u,v=np.moveaxis(params[ix],2,0)
    I=c*a[:,0]
    row=ix+(q.origin.to_numpy(),)
    p=T[row];d=R[row]
    ratio=adjust(b,p,u,v)
    return I[:,None]*ratio,c,I,(b,p,d,u,v),np.log(ratio)


def transitions(q,m,v,I):
    b,p,d,u,v1=m
    direct=I[:,None]*adjust(b,d,u,v1)
    y=q.rv.to_numpy()
    dir_loss=pd.DataFrame(loss(y[:,None],direct)).groupby(q.ticker.to_numpy()).mean().mean()
    extra=loss(y[:,None],v)-loss(y,I)[:,None]
    for j,k in enumerate(K):
        e=q.zt.to_numpy()==j+1
        alarm=p[:,j]>=.2
        false=alarm&~e
        yield dict(k=k,n=len(e),events=int(e.sum()),dates=q.loc[e,'tp'].nunique(),
              q=b[:,j].mean(),p=p[:,j].mean(),direct=d[:,j].mean(),
              brier0=((b[:,j]-e)**2).mean(),brier=((p[:,j]-e)**2).mean(),
              brier_dir=((d[:,j]-e)**2).mean(),loss_dir=dir_loss.iloc[j],
              alerts=int(alarm.sum()),false=int(false.sum()),cost=extra[false,j].sum()/len(e))


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[];ev=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw,seq=read_raw(f'{year}-12-31')
        p=attach(raw,control.pairs(raw),seq,True)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start,seq,block==str(year))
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
                    ev.extend(dict(branch=branch,h=h,**record) for record in transitions(q,ok,x,i))
                    for r,ticker in enumerate(TICKERS):
                        use=q.ticker.eq(ticker).to_numpy()
                        for j,k in enumerate(K):
                            n,num=model[1][H.index(h),r,j,:2]
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                                   events=int(num),changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(ev).to_csv(OUT/'transitions.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_539/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw,seq=read_raw(end)
    return raw,seq,attach(raw,control.pairs(raw),seq,True)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_539/REZ.csv').is_file()
    return fit(final_history(period)[2],cutoff,final_history(period)[1])


def levels(raw,p,query,U,period):
    q=attach(raw,control.features(raw,query[['ticker','date','h']]),final_history(period)[1])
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
def forecasts(period,h,n=539):
    assert FINAL_APPROVED and n==539
    base=previous.source.stream(period,h)
    raw,_,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H539_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_539/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_539/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[539]=rules
    previous.metrics.audit(539,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[539]=rules;previous.core.binding.retained_baseline(539);previous.metrics.old.rmse_comparison(539)
    for rule in rules:previous.metrics.old.benchmark_tables(539,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_539/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_539.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_539.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_539.csv',index=False)
    print('539 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
