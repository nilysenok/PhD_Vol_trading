"""K529 independent verifier, only previous audit libraries."""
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

OUT=ROOT/'proverka/early_526'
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
    ainputs=pd.read_csv(audit.OUT/'inputs.csv').set_index(['end','ticker'])
    pieces=[]
    for name in TICKERS:
        path=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
        bars=audit.read(path,['timestamp','open','close'],end)
        known=ainputs.loc[(end,name)]
        assert audit.sha(bars)==known.bar_sha256 and len(bars)==known.rows and known.panel_sha256==sha
        parts=split_days(bars)
        pieces.append(parts[['rv',*PARTS]].assign(ticker=name).rename_axis('date').reset_index())
    result=raw.merge(pd.concat(pieces),on=['ticker','date'],suffixes=('','_independent'),how='outer',validate='one_to_one')
    assert len(result)==len(raw) and not audit.mismatch(result.rv_independent,result.rv).any()
    return result.drop(columns='rv_independent').sort_values(['ticker','date']).reset_index(drop=True)

from math import fsum
from krug522 import audit
PARTS=['N5','R5','N22','R22','N63','R63']
BINS=['s'+x for x in PARTS]


def fragments(c,o):
    z=np.log(c[1:]/c[:-1])
    n=len(z)
    e=z*z
    total=fsum(e)
    joined=np.add.reduceat(z,np.arange(0,n,2,dtype=int))
    q=fsum(joined*joined)
    excess=min(total,max(0.,n*(total-q)/(n//2))) if n>=2 else 0.
    out=[excess,o+(total-excess)]
    for sel in (c[2:]==c[:-2],c[1:-1]==c[:-2]):
        mask=np.zeros(n,bool)
        mask[1:]=sel&(c[2:]!=c[1:-1])
        out.extend([fsum(e[mask]),o+fsum(e[~mask])])
    return out


def split_days(t):
    old=audit.bars(t)
    keys=t.timestamp.dt.normalize().to_numpy()
    c=t.close.to_numpy(float)
    start=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]
    chunks=np.split(c,start[1:])
    out=[]
    for i,chunk in zip(start,chunks):
        o=0. if i==0 else np.square(np.log(chunk[0]/c[i-1]))
        out.append(fragments(chunk,o))
    parts=pd.DataFrame(out,index=pd.DatetimeIndex(keys[start]),columns=PARTS)
    r=old[['rv']].join(parts,validate='one_to_one')
    assert (r.to_numpy()>=0).all() and np.isfinite(r.to_numpy()).all()
    for k in K: assert not audit.mismatch(r[f'N{k}']+r[f'R{k}'],r.rv).any()
    return r


def states(raw,query):
    q=control.features(raw,query)
    data=np.zeros((len(q),7),bool)
    for name,i in q.groupby('ticker').indices.items():
        z=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=z.date.searchsorted(q.iloc[i].date,side='left')
        ids=stop>=22
        slots=stop[ids,None]+np.arange(-22,0)
        data[i[ids],0]=z.rv.to_numpy(float)[slots[:,-1]]>q.B.to_numpy()[i[ids]]
        for j,c in enumerate(PARTS):
            w=z[c].to_numpy(float)[slots]
            data[i[ids],j+1]=22*w[:,-1]>np.fromiter(map(fsum,w),float,count=len(w))
    q[['sY',*BINS]]=data
    return q


def pairs(raw):
    x=control.pairs(raw)
    origin=states(raw,raw[['ticker','date']]).drop(columns=['B','x','X'])
    y=raw[['ticker','date',*PARTS]].rename(columns={'date':'tp'})
    p=x.merge(origin,on=['ticker','date'],validate='many_to_one').merge(y,on=['ticker','tp'],validate='many_to_one')
    assert len(p)==len(x)
    return p


def mapping(q):
    i=pd.Index(TICKERS).get_indexer(q.ticker)
    h=pd.Index(H).get_indexer(q.h)
    assert (i>=0).all() and (h>=0).all()
    return (h*17+i)*2,q[['sY',*BINS]].to_numpy(dtype=int),h


def avg(cell,y,anchor):
    n=np.bincount(cell,minlength=102).reshape(3,17,2)
    s=np.bincount(cell,weights=y,minlength=102).reshape(3,17,2)
    g=(s.sum(axis=1)+22*anchor[:,None])/(n.sum(axis=1)+22)
    return ((s+22*g[:,None,:])/(n+22)).reshape(-1)


def fit(p,cutoff):
    v0=control.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)
    use&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[use]
    f=control.predict(z,v0)[0][:,1]
    y=z.rv.to_numpy(float)/f
    t=z[PARTS].to_numpy(float)/f[:,None]
    idx,s,h=mapping(z)
    table=[avg(idx+s[:,0],y,np.ones(3))]
    for j in range(0,6,2):
        a,b=t[:,j],t[:,j+1]
        pi=(np.bincount(h,weights=a,minlength=3)+.5)/(np.bincount(h,weights=a+b,minlength=3)+1)
        for pos,prior in [(j,pi),(j+1,1-pi)]:
            cell=idx+s[:,pos+1]
            table.extend([avg(cell,t[:,pos],prior),avg(cell,y*prior[h],prior)])
    return v0,np.array(table)


def predict(q,model):
    v0,table=model
    f=control.predict(q,v0)[0][:,1]
    index,s,h=mapping(q)
    C=f*table[0,index+s[:,0]]
    lookup=(index[:,None]+s[:,1:]).repeat(2,axis=1)
    parts=table[np.arange(1,13),lookup].reshape(len(q),3,2,2)
    sums=f[:,None,None]*parts.sum(axis=2)
    mix=s[:,1::2]!=s[:,2::2]
    assert (sums[q.B.gt(0).to_numpy()]>0).all()
    return sums[:,:,0],C,f,sums[:,:,1],mix


def early():
    assert EARLY_APPROVED and not FINAL_APPROVED
    OUT.mkdir(exist_ok=True)
    rows=[];diagnostics=[]
    for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
        raw=read_raw(f'{year}-12-31')
        p=pairs(raw)
        blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
        blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
        for block,start,end in blocks:
            model=fit(p,start)
            q=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)].copy()
            X,V,q["V0"],D,mixed=predict(q,model)
            q['V']=V
            for j,k in enumerate(K):
                q['estimate']=X[:,j]
                q['D']=D[:,j]; change=np.log(X[:,j]/D[:,j])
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
                            up=int((change[idx]>1e-12).sum())
                            down=int((change[idx]<-1e-12).sum())
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(idx.sum()),up=up,down=down,positive=int(q.loc[idx,f'N{k}'].gt(0).sum()),mixed=int(mixed[idx,j].sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_526/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_526/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=states(raw,query[['ticker','date','h']])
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
def forecasts(period,h,n=526):
    assert FINAL_APPROVED and n==526
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H526_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_526/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_526/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[526]=rules
    previous.metrics.audit(526,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[526]=rules;previous.core.binding.retained_baseline(526);previous.metrics.old.rmse_comparison(526)
    for rule in rules:previous.metrics.old.benchmark_tables(526,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_526/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_526.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_526.csv',index=False)
    print('526 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
