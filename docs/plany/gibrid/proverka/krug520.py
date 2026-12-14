"""Independent K523 verifier. Uses only previous auditors, no implementation imports."""
from pathlib import Path
import sys
import argparse
import hashlib
from functools import lru_cache
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import krug518 as old
from krug518 import ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,prior,regress,gamma

OUT=ROOT/'proverka/early_520'
EARLY_APPROVED=False
FINAL_APPROVED=False
INPUTS=[]


def digest(df):
    return hashlib.sha256(pd.util.hash_pandas_object(df,index=False).to_numpy().tobytes()).hexdigest()


def read_raw(end):
    assert pd.Timestamp(end)<=pd.Timestamp('2026-02-03')
    assert EARLY_APPROVED or FINAL_APPROVED
    if not FINAL_APPROVED:
        assert pd.Timestamp(end)<=pd.Timestamp('2018-12-31')
    prior.EARLY_APPROVED=EARLY_APPROVED
    prior.FINAL_APPROVED=FINAL_APPROVED
    raw=prior.read_raw(end)
    sha=digest(raw)
    if not FINAL_APPROVED:
        ref=pd.read_csv(ROOT/'g006/checks/k517/INPUTS.csv').set_index('branch')
        row=ref.loc['full' if end.startswith('2016') else 'T2019']
        assert row.sha256==sha and row.n==len(raw)
    INPUTS.append(dict(end=end,rows=len(raw),first=raw.date.min(),last=raw.date.max(),sha256=sha))
    return raw

def scan(y,B):
    """Last observed day. Age -1 is quiet, NaN is unknown."""
    age=np.full(len(y),np.nan)
    repeats=age.copy()
    starts=age.copy()
    initial=None
    for j,(value,base) in enumerate(zip(y,B)):
        if not (np.isfinite(base) and base>0 and np.isfinite(value) and value>=0):
            initial=None
            continue
        if initial is None:
            if value>base:
                continue
            initial=-1
        starts[j]=0.
        if initial>=0:
            anchor=B[initial]
            if value<=anchor:
                initial=-1
            else:
                repeats[j]=repeats[j-1]+int(value>4*anchor)
        elif value>4*base:
            initial=j
            starts[j]=1.
            repeats[j]=0.
        age[j]=j-initial if initial>=0 else -1.
    return age,repeats,starts


def ledger(raw):
    assert not raw.duplicated(['ticker','date']).any()
    q=control.features(raw,raw[['ticker','date','rv']]).sort_values(['ticker','date'])
    tables=[]
    for name,p in q.groupby('ticker'):
        v=p.rv.to_numpy(float).copy()
        if name=='IRAO':
            v[p.date.eq(BAD)]=np.nan
        a,r,s=scan(v,p.B.to_numpy())
        tables.append(p[['ticker','date']].assign(age=a,repeats=r,start=s))
    table=pd.concat(tables,ignore_index=True)
    bydate=table.pivot(index='date',columns='ticker',values='start').reindex(columns=TICKERS)
    share=pd.DataFrame({name:bydate.drop(columns=name).sum(axis=1,min_count=16)/16 for name in TICKERS})
    ii=share.index.get_indexer(table.date)
    jj=share.columns.get_indexer(table.ticker)
    table['quiet']=np.where(table.age.eq(-1),share.to_numpy()[ii,jj],np.nan)
    return table


def assign_prior(q,t):
    past=np.full(len(q),-1)
    for name,row in q.groupby('ticker',sort=False).indices.items():
        subset=t[t.ticker==name]
        pos=subset.date.searchsorted(q.date.iloc[row],side='left')-1
        history=pos>=0
        past[row[history]]=subset.index.to_numpy()[pos[history]]
    fields=t.reindex(past)
    assert ((fields.date.to_numpy()<q.date.to_numpy())|fields.date.isna().to_numpy()).all()
    return q.assign(d=fields.date.to_numpy(),age=fields.age.to_numpy(),repeats=fields.repeats.to_numpy(),
                    quiet=fields.quiet.to_numpy())


def queries(raw,request,table):
    return assign_prior(control.features(raw,request),table)


def pairs(raw,table):
    return assign_prior(control.pairs(raw),table)


def curves(table,cutoff):
    past=table.loc[table.date.lt(cutoff)].copy()
    previous=past.groupby('ticker').age.shift()
    eligible=previous.ge(0)&past.age.notna()
    rows=past.loc[eligible,['ticker','age']].copy()
    rows['j']=previous.loc[eligible].astype(int)
    rows['exit']=rows.age.eq(-1)
    width=int(rows.j.max())+1 if len(rows) else 0
    R=np.zeros((17,width),dtype=int)
    E=np.zeros_like(R)
    paper=pd.Index(TICKERS).get_indexer(rows.ticker)
    np.add.at(R,(paper,rows.j),1)
    np.add.at(E,(paper,rows.j),rows.exit.to_numpy(int))
    if R.sum():
        fallback=E.sum()/R.sum()
        common=np.divide(E.sum(axis=0),R.sum(axis=0),out=np.full(width,fallback),where=R.sum(axis=0)>0)
        hazard=(E+22*common)/(R+22)
        assert np.all((0<=hazard)&(hazard<=1))
    else:
        fallback=np.nan
        hazard=np.full(R.shape,np.nan)
    counts={}
    for i,name in enumerate(TICKERS):
        p=past[past.ticker==name]
        start=int(p.start.sum())
        again=int((p.repeats>p.repeats.shift()).sum())
        a=p.age.to_numpy()
        cens=int(np.sum((a>=0)&np.isnan(np.r_[a[1:],np.nan][:len(a)])))
        assert start==E[i].sum()+cens
        counts[name]=dict(R=int(R[i].sum()),E=int(E[i].sum()),starts=start,repeats=again,censored=cens)
    return hazard,fallback,counts


def signals(q,model):
    hazard,fallback,_=model
    m=np.full((len(q),3),np.nan)
    active=q.age.ge(0).to_numpy()
    m[active,0]=np.log1p(q.repeats.to_numpy()[active])
    m[:,2]=q.quiet.to_numpy()
    if np.isfinite(fallback):
        for (name,h),i in q.groupby(['ticker','h'],sort=False).indices.items():
            idx=i[active[i]]
            if not len(idx):
                continue
            j=q.age.iloc[idx].to_numpy(int)[:,None]+np.arange(h+1)
            risk=np.full(j.shape,fallback)
            ok=j<hazard.shape[1]
            risk[ok]=hazard[TICKERS.index(name),j[ok]]
            m[idx,1]=(1-risk).prod(axis=1)
    return m


def regression(x,m,r):
    a,b=regress(x,m,r)
    g=0. if len(m)==0 or np.ptp(m)==0 else gamma(m-a-b*x,r)
    assert np.isfinite([a,b,g]).all()
    return a,b,g,len(x)


def fit(history,cutoff):
    p,table=history
    personal=control.fit(p,cutoff)
    curve=curves(table,cutoff)
    eligible=p.tp.lt(cutoff)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    eligible&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[eligible].copy()
    ratio=z.rv.to_numpy()/control.predict(z,personal)[0][:,1]
    result={}
    m=signals(z,curve)
    groups=z.groupby(['ticker','h']).indices
    for name in TICKERS:
        for h in H:
            ix=groups.get((name,h),np.array([],int))
            for j,k in enumerate(K):
                v=ix[np.isfinite(m[ix,j])]
                result[name,h,k]=regression(z.x.to_numpy()[v],m[v,j],ratio[v])
    return personal,curve,result


def predict(q,model):
    personal,curve,coef=model
    V=control.predict(q,personal)[0][:,1]
    X=np.repeat(V[:,None],3,axis=1)
    avail=np.zeros_like(X,dtype=bool)
    change=np.zeros_like(X,dtype=bool)
    m=signals(q,curve)
    for (name,h),ix in q.groupby(['ticker','h'],sort=False).indices.items():
        for j,k in enumerate(K):
            a,b,g,_=coef[name,h,k]
            v=ix[np.isfinite(m[ix,j])&np.isfinite(V[ix])]
            dz=g*(m[v,j]-a-b*q.x.to_numpy()[v])
            X[v,j]*=np.exp(dz)
            avail[v,j]=True
            change[v,j]=np.abs(dz)>1e-12
    return X,V,avail,change

def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];spells=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        table=ledger(raw)
        p=pairs(raw,table)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit((p,table),start)
            if block==str(year):
                for name,counts in model[1][2].items():
                    spells.append(dict(branch=branch,ticker=name,**counts))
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
    pd.DataFrame(spells).to_csv(OUT/'spells.csv',index=False)


import compact519
@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_520/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    profiles=ledger(raw)
    return raw,(pairs(raw,profiles),profiles)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_520/REZ.csv').is_file()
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
def forecasts(period,h,n=520):
    assert FINAL_APPROVED and n==520
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H520_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_520/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_520/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[520]=rules
    previous.metrics.audit(520,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[520]=rules;previous.core.binding.retained_baseline(520);previous.metrics.old.rmse_comparison(520)
    for rule in rules:previous.metrics.old.benchmark_tables(520,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_520/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_520.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_520.csv',index=False)
    print('520 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
