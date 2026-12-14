"""K540. Previous audits for the personal regression and target calendar only."""
import argparse
from functools import lru_cache
import numpy as np
import pandas as pd
import krug530 as prior
from krug530 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,decomposition,BARS
from krug533 import mark
from krug535 import fit,predict,COLS

OUT=ROOT/'proverka/early_537'
EARLY_APPROVED=False
FINAL_APPROVED=False
CLOCKS={}
SUPPORT=[]
NAMES=['breadth',*COLS,'observed','expected']


def history(j,u):
    ok=(j!=2)&(u!=2)
    def before(x):
        return np.cumsum(x,axis=0)-x.astype(int)
    n=before(ok)
    p=(1.+before((j==1)&ok))/(2+n)
    q=(1.+before((u==1)&ok))/(2+n)
    return ok,p,q


def signals(j,u):
    ok,p,q=history(j,u)
    matrix=np.full((len(j),j.shape[1],6),np.nan)
    for i in range(j.shape[1]):
        active=ok.copy()
        active[:,i]=False
        n=active.sum(axis=1)
        keep=n>=2
        who=active[keep]
        r=np.where(who,j[keep]-p[keep],0.)
        v=np.where(who,u[keep]-q[keep],0.)
        no_events=np.prod(np.where(who,1-p[keep],1.),axis=1)
        any_event=np.any(who&(j[keep]==1),axis=1)
        pairs=np.sum(r[:,1:]*np.cumsum(r[:,:-1],axis=1),axis=1)
        size=n[keep]
        matrix[keep,i,:]=np.column_stack([size/16.,any_event-(1.-no_events),pairs/np.sqrt(size*(size-1)/2),
                                            np.sum(r*v,axis=1)/np.sqrt(size),any_event,1.-no_events])
    return matrix


def nodes(raw):
    dates=pd.DatetimeIndex(raw.date.unique()).sort_values()
    j=np.full((len(dates),17),2,int)
    u=j.copy()
    for i,name in enumerate(TICKERS):
        z=raw.loc[raw.ticker.eq(name)].sort_values('date')
        rows=dates.get_indexer(z.date)
        j[rows,i]=mark(z.P22.to_numpy())[0]
        rv=z.rv.to_numpy(float).copy()
        rv[(rv<=0)|~np.isfinite(rv)]=np.nan
        if name=='IRAO':rv[z.date.eq(BAD).to_numpy()]=np.nan
        u[rows,i]=mark(rv)[0]
    return dates,signals(j,u)


def attach(raw,query):
    result=prior.attach(raw,query)
    dates,cube=CLOCKS[id(raw)]
    pos=dates.searchsorted(query.date,side='left')-1
    known=pos>=0
    j=pd.Index(TICKERS).get_indexer(query.ticker)
    table=np.full((len(query),len(NAMES)),np.nan)
    table[known]=cube[pos[known],j[known]]
    result[NAMES]=table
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
    CLOCKS[id(raw)]=nodes(raw)
    if not FINAL_APPROVED:
        year=int(end[:4])
        q=raw.loc[raw.date.dt.year.eq(year),['ticker','date']]
        features=attach(raw,control.features(raw,q))
        counts=(features[COLS].abs()>1e-12).sum(axis=0).tolist()
        SUPPORT.append(dict(year=year,dates=q.date.nunique(),rows=len(q),available=int(features.breadth.notna().sum()),
                            p5=counts[0],p22=counts[1],p63=counts[2],
                            observed=features.observed.mean(),expected=features.expected.mean()))
    return raw


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[];parts=[]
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
                    for r,ticker in enumerate(TICKERS):
                        for j,k in enumerate(K):
                            n,*_,g=model[2][H.index(h),r,j]
                            beta=model[1][H.index(h),r,-1]
                            use=q.ticker.eq(ticker).to_numpy()
                            available=int(ok[use,j].sum())
                            changed=int((abs(change[use,j])>1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(n),
                                                   beta=beta,gamma=g,available=available,changed=changed))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(parts).to_csv(OUT/'decomposition.csv',index=False)
    pd.DataFrame(BARS).to_csv(OUT/'sources.csv',index=False)
    pd.DataFrame(SUPPORT).to_csv(OUT/'support.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_537/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,attach(raw,control.pairs(raw))



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_537/REZ.csv').is_file()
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
def forecasts(period,h,n=537):
    assert FINAL_APPROVED and n==537
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H537_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_537/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_537/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[537]=rules
    previous.metrics.audit(537,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[537]=rules;previous.core.binding.retained_baseline(537);previous.metrics.old.rmse_comparison(537)
    for rule in rules:previous.metrics.old.benchmark_tables(537,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_537/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_537.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_537.csv',index=False)
    pd.DataFrame(BARS).to_csv(ROOT/'proverka/SOURCES_537.csv',index=False)
    print('537 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
