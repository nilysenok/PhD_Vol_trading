"""K521 independent forecast reconstruction using the K520 auditor for personal V0."""
import argparse
from functools import lru_cache
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug513 as prior
from krug513 import ROOT,DATA,TICKERS,K,BAD,loss,load
sys.path.insert(0,str(ROOT/'g006/checks/k517'))
import memory as control

OUT=ROOT/'proverka/early_518'
EARLY_APPROVED=False
FINAL_APPROVED=False
H=(1,5,22)
EPS=1e-12


def read_raw(end):
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    return prior.read_raw(end)


def design(raw):
    """Build every date, including the last d without observed next session."""
    frames=[]
    for ticker in TICKERS:
        p=raw.loc[raw.ticker.eq(ticker)].sort_values('date').copy()
        y=p.rv.to_numpy(float).copy()
        if ticker=='IRAO':
            y[p.date.eq(BAD)]=np.nan
        u=np.full(len(p),np.nan)
        if len(p)>=22:
            w=np.lib.stride_tricks.sliding_window_view(y,22)
            ok=np.isfinite(w).all(axis=1)&(w>0).all(axis=1)
            u[np.flatnonzero(ok)+21]=np.log(w[ok,-1])-np.log(w[ok].mean(axis=1))
        p['u']=u
        p['next_u']=p.u.shift(-1)
        p['next_date']=p.date.shift(-1)
        frames.append(p)
    wide=pd.concat(frames).pivot(index='date',columns='ticker',values=['u','next_u','next_date'])
    return (wide.u.loc[:,TICKERS].astype(float).sort_index(),
            wide.next_u.loc[:,TICKERS].astype(float).sort_index(),
            wide.next_date.loc[:,TICKERS].apply(pd.to_datetime).sort_index())


def queries(raw,request,mat):
    q=control.features(raw,request)
    dates=np.full(len(q),np.datetime64('NaT'),dtype='datetime64[ns]')
    for ticker,ix in q.groupby('ticker',sort=False).indices.items():
        d=np.sort(raw.date[raw.ticker.eq(ticker)].to_numpy())
        pos=d.searchsorted(q.date.iloc[ix].to_numpy(),side='left')-1
        dates[ix[pos>=0]]=d[pos[pos>=0]]
    ok=~pd.isna(dates)
    assert (dates[ok]<q.date.to_numpy()[ok]).all()
    return q.assign(d=dates)


def regress(x,m,r):
    mass=r.sum()
    if mass==0:
        return 0.,0.
    mx=(r*x).sum()/mass
    mm=(r*m).sum()/mass
    dx=x-mx
    den=np.sum(r*dx*dx)
    b=np.sum(r*dx*(m-mm))/den if np.sqrt(den/mass)>EPS else 0.
    return mm-b*mx,b


def weights(mat,cutoff,i,lead):
    m,n,d=mat
    mask=(m.index<cutoff)&m.notna().all(axis=1)
    if lead:
        mask&=d.iloc[:,i].lt(cutoff)&n.iloc[:,i].notna()
    if mask.sum()<22:
        return None
    x=m.loc[mask].to_numpy()
    a=x[:,i].copy()
    y=n.loc[mask].iloc[:,i].to_numpy() if lead else a
    z=np.column_stack((x,y))
    z-=z.mean(axis=0)
    if lead and np.std(a)>EPS:
        v=a-a.mean()
        z-=np.outer(v,(v[:,None]*z).sum(axis=0)/np.sum(v*v))
        z-=z.mean(axis=0)
    scale=np.sqrt(np.mean(z*z,axis=0))
    u=np.divide(z,scale,out=np.zeros_like(z),where=scale>EPS)
    w=np.clip(np.mean(u[:,:17]*u[:,17:],axis=0),-1,1)
    w[i]=0.
    den=np.abs(w).sum()
    return w/den if den>EPS else None


def market(mat,cutoff):
    m=mat[0].dropna()
    x=m.to_numpy()
    out={}
    for i,ticker in enumerate(TICKERS):
        columns=[np.median(np.delete(x,i,axis=1),axis=1)]
        for lead in (False,True):
            w=weights(mat,cutoff,i,lead)
            columns.append(np.sum(x*w,axis=1) if w is not None else np.full(len(m),np.nan))
        out[ticker]=pd.DataFrame(np.column_stack(columns),index=m.index,columns=K)
    return out


def gamma(z,r):
    if len(r)<22 or r.sum()==0:
        return 0.
    def derivative(g):
        return np.sum(z*(1-r*np.exp(-g*z)))+22*g
    lo=-1.
    hi=1.
    if derivative(lo)>=0:
        return lo
    if derivative(hi)<=0:
        return hi
    for _ in range(54):
        g=(lo+hi)/2
        if derivative(g)>0:
            hi=g
        else:
            lo=g
    return (lo+hi)/2


def fit(history,cutoff):
    p,mat=history
    personal=control.fit(p,cutoff)
    m=market(mat,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[eligible].copy()
    z['r']=z.rv.to_numpy()/control.predict(z,personal)[0][:,1]
    result={}
    for ticker in TICKERS:
        for h in H:
            q=z.loc[z.ticker.eq(ticker)&z.h.eq(h)]
            signals=m[ticker].reindex(q.d)
            for k in K:
                ok=signals[k].notna().to_numpy()
                x=q.x.to_numpy()[ok]
                r=q.r.to_numpy()[ok]
                v=signals[k].to_numpy()[ok]
                a,b=regress(x,v,r)
                g=gamma(v-a-b*x,r)
                result[ticker,h,k]=(a,b,g,len(x))
    return personal,m,result


def predict(q,model):
    personal,m,coef=model
    V=control.predict(q,personal)[0][:,1]
    X=np.repeat(V[:,None],3,axis=1)
    avail=np.zeros_like(X,dtype=bool)
    change=np.zeros_like(X,dtype=bool)
    for (ticker,h),ix in q.groupby(['ticker','h'],sort=False).indices.items():
        part=q.iloc[ix]
        signals=m[ticker].reindex(part.d)
        for j,k in enumerate(K):
            a,b,g,_=coef[ticker,h,k]
            v=signals[k].to_numpy()
            ok=np.isfinite(v)&np.isfinite(V[ix])
            dz=g*(v[ok]-a-b*part.x.to_numpy()[ok])
            X[ix[ok],j]*=np.exp(dz)
            avail[ix[ok],j]=True
            change[ix[ok],j]=np.abs(dz)>1e-12
    return X,V,avail,change


def pairs(raw):
    mat=design(raw)
    p=control.pairs(raw)
    q=queries(raw,p[['ticker','date']],mat)
    np.testing.assert_allclose(q.x,p.x,equal_nan=True)
    return p.assign(d=q.d),mat


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        history=pairs(raw)
        p=history[0]
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(history,start)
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


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_518/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_518/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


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
def forecasts(period,h,n=518):
    assert FINAL_APPROVED and n==518
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H518_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=pd.read_parquet(DATA/f'krug_518/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_518/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[518]=rules
    previous.metrics.audit(518,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[518]=rules;previous.core.binding.retained_baseline(518);previous.metrics.old.rmse_comparison(518)
    for rule in rules:previous.metrics.old.benchmark_tables(518,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_518/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_518.csv',index=False)
    print('518 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
