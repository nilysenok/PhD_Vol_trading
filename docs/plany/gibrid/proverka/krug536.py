"""K536. Independent replay with previous K536 controls and inputs."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug530 as prior
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS

OUT=ROOT/'proverka/early_536'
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


LABELS={}
PEERS=[f'peerL{i}' for i in range(17)]


def enrich(raw):
    labels=np.empty(len(raw),int)
    for name,i in raw.groupby('ticker').indices.items():
        z=raw.iloc[i]
        assert z.date.is_monotonic_increasing and z.date.is_unique
        labels[i]=mark(z.P22.to_numpy())[0]
    result=raw.assign(J=labels)
    panel=result.pivot(index='date',columns='ticker',values='J').reindex(columns=TICKERS).fillna(2).astype(int).sort_index()
    count=panel.eq(1).sum(axis=1)
    known=panel.ne(2).any(axis=1)
    code=np.where(known,1+np.minimum(2,count),0).astype(int)
    LABELS[id(result)]=(pd.DatetimeIndex(panel.index),panel.to_numpy(),code)
    # H is a target label only; a second observed event excludes one's own.
    result['sync']=result.J.eq(1)&result.date.map(count).ge(2)
    return result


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
    dates,panel,codes=LABELS[id(raw)]
    positions=dates.searchsorted(query.date,side='left')-1
    exists=positions>=0
    peers=np.full((len(q),17),2,int);states=np.zeros(len(q),int)
    peers[exists]=panel[positions[exists]];states[exists]=codes[positions[exists]]
    ix=pd.Index(TICKERS).get_indexer(q.ticker)
    assert (ix>=0).all()
    q[PEERS]=peers
    q['S']=states
    q['Lcode']=peers[np.arange(len(q)),ix]
    return q


def pairs(raw):
    x=attach(raw,control.pairs(raw))
    source=raw[['ticker','date','J','sync']].rename(columns={'date':'tp'})
    p=x.merge(source,on=['ticker','tp'],how='left',validate='many_to_one')
    assert len(x)==len(p) and p.J.notna().all()
    return p


def moments(S,L,J,Hmark,r):
    N=len(r);counts=np.bincount(J,minlength=3)
    sums=np.bincount(J,weights=r,minlength=3)
    A=(r.sum()+22)/(N+22)
    mu=(sums+22*A)/(counts+22)
    known=J!=2;event=J==1
    a=(known.sum()+2)/(N+3)
    q=(event.sum()+1)/(known.sum()+2)
    conditional=[]
    for x,ncells in [(S,4),(L,3)]:
        den=np.bincount(x[known],minlength=ncells)
        num=np.bincount(x[event],minlength=ncells)
        conditional.append((num+22*q)/(den+22))
    g=(Hmark[event].sum()+1)/(event.sum()+2)
    n=np.bincount(S[event],minlength=4)
    z=np.bincount(S[event],weights=Hmark[event],minlength=4)
    gS=(z+22*g)/(n+22)
    markmeans=np.array([(r[event&(Hmark==h)].sum()+22*mu[1])/(sum(event&(Hmark==h))+22) for h in (0,1)])
    b=(1-gS)*markmeans[0]+gS*markmeans[1]
    return dict(a=a,q=q,mu=mu,qS=conditional[0],qL=conditional[1],bS=b,n=N,known=int(known.sum()),events=int(event.sum()))


def balance(a,l,qS):
    assert np.isfinite(a).all() and (a>0).all()
    assert ((l>0)&(l<1)).all() and ((qS>0)&(qS<1)).all()
    target=np.sum(a*qS,axis=-1)
    logits=np.log(l)-np.log1p(-l)
    lower=np.full(target.shape,-64.);upper=np.full(target.shape,64.)
    sigmoid=lambda z:1/(1+np.exp(-z))
    assert np.all(np.sum(a*sigmoid(logits+lower[...,None]),axis=-1)<=target)
    assert np.all(np.sum(a*sigmoid(logits+upper[...,None]),axis=-1)>=target)
    for _ in range(80):
        midpoint=(lower+upper)/2
        below=np.sum(a*sigmoid(logits+midpoint[...,None]),axis=-1)<target
        lower=np.where(below,midpoint,lower)
        upper=np.where(below,upper,midpoint)
    p=sigmoid(logits+((lower+upper)/2)[...,None])
    np.testing.assert_allclose(np.sum(a*p,axis=-1),target,rtol=0,atol=1e-12)
    return p


def fit(p,cutoff):
    base=prior.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[use&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    c=prior.predict(z,base)[0][:,1]
    r=z.rv.to_numpy()/c
    indices=z.groupby(['h','ticker']).indices
    info={h:{} for h in H}
    totals=np.zeros((3,17,3),int)
    for j,h in enumerate(H):
        for i,name in enumerate(TICKERS):
            take=indices.get((h,name),np.array([],int))
            m=moments(z.S.to_numpy()[take],z.Lcode.to_numpy()[take],z.J.to_numpy()[take],z.sync.to_numpy()[take].astype(int),r[take])
            info[h][name]=m
            totals[j,i]=m['n'],m['events'],m['known']
    return base,info,totals


def predict(q,model):
    base,info,_=model
    c=prior.predict(q,base)[0][:,1]
    v=np.full((len(q),3),np.nan);d=np.full(len(q),np.nan)
    probabilities=np.full((len(q),3),np.nan);sizes=probabilities.copy();qzero=np.full(len(q),np.nan)
    for h,idx in q.groupby('h').indices.items():
        models=[info[h][name] for name in TICKERS]
        a=np.array([p['a'] for p in models]);qbase=np.array([p['q'] for p in models]);mu=np.stack([p['mu'] for p in models])
        qS=np.stack([p['qS'] for p in models]);qL=np.stack([p['qL'] for p in models]);bS=np.stack([p['bS'] for p in models])
        states=q.S.to_numpy()[idx]
        p5=qS[:,states].T
        peers=q[PEERS].to_numpy(int)[idx]
        local=qL[np.arange(17)[None,:],peers]
        p22=balance(a,local,p5)
        severity=bS[:,states].T
        names=pd.Index(TICKERS).get_indexer(q.ticker.iloc[idx])
        rows=np.arange(len(idx))
        per=np.column_stack([p5[rows,names],p22[rows,names],p5[rows,names]])
        marks=np.column_stack([mu[names,1],mu[names,1],severity[rows,names]])
        aa=a[names,None]
        value=(1-aa)*mu[names,2,None]+aa*((1-per)*mu[names,0,None]+per*marks)
        v[idx]=c[idx,None]*value
        d[idx]=c[idx]*((1-a[names])*mu[names,2]+a[names]*((1-qbase[names])*mu[names,0]+qbase[names]*mu[names,1]))
        probabilities[idx]=per;sizes[idx]=marks;qzero[idx]=qbase[names]
    meta=dict(p=probabilities,size=sizes,q=qzero)
    return v,c,d,meta,np.log(v/d[:,None])


def events(q,meta,c,d,v):
    y=q.rv.to_numpy();known=q.J.to_numpy()!=2;event=q.J.to_numpy()==1
    result=[]
    for j,k in enumerate(K):
        probability=meta['p'][:,j]
        alerts=known&(probability>=.2);false=alerts&~event
        mae=float(abs(y[event]/c[event]-meta['size'][event,j]).mean()) if event.any() else np.nan
        result.append(dict(k=k,n=len(q),known=int(known.sum()),events=int(event.sum()),sync=int(q.sync.sum()),
          brier=float(np.mean((probability[known]-event[known])**2)) if known.any() else np.nan,
          brier0=float(np.mean((meta['q'][known]-event[known])**2)) if known.any() else np.nan,
          alerts=int(alerts.sum()),false=int(false.sum()),cost=float((loss(y[false],v[false,j])-loss(y[false],d[false])).sum()/len(q)),mae=mae))
    return result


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
                    ev.extend(dict(branch=branch,h=h,**row) for row in events(q,ok,c,i,x))
                    for r,ticker in enumerate(TICKERS):
                        n,num,known=model[2][H.index(h),r]
                        for j,k in enumerate(K):
                            use=q.ticker.eq(ticker).to_numpy()
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=n,
                                                   known=known,events=num,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(ev).to_csv(OUT/'events.csv',index=False)
    pd.DataFrame(BARS).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_536/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_536/REZ.csv').is_file()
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
def forecasts(period,h,n=536):
    assert FINAL_APPROVED and n==536
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H536_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_536/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_536/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[536]=rules
    previous.metrics.audit(536,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[536]=rules;previous.core.binding.retained_baseline(536);previous.metrics.old.rmse_comparison(536)
    for rule in rules:previous.metrics.old.benchmark_tables(536,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_536/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_536.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_536.csv',index=False)
    pd.DataFrame(BARS).to_csv(ROOT/'proverka/SOURCES_536.csv',index=False)
    print('536 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
