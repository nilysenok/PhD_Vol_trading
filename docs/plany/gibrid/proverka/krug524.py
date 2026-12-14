"""K527 independent. K525 and RVI470 audit re-used."""
import argparse
from functools import lru_cache
from math import fsum
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import krug522 as previous522
import rvi470_audit as rvi
from krug522 import ROOT,DATA,TICKERS,K,BAD,loss,load,control,H,compact519,INPUTS

OUT=ROOT/'proverka/early_524'
EARLY_APPROVED=False
FINAL_APPROVED=False
FLAGS=['RVI_level','F5','F22','F63']
# Each row represents one calibration for O or I. The last field indexes the respective flag.
CELLS=((0,0),(1,0),(0,1),(1,1),(0,2),(1,3),(0,4),(1,4))


def shape(p):
    z=np.log(p[1:]/p[:-1])
    energy=z*z
    total=fsum(energy)
    if not total:
        return [np.nan]*4
    reverse=fsum(np.maximum(-2*z[:-1]*z[1:],0))/fsum(energy[1:]+energy[:-1])
    time=fsum(np.arange(1,51)*energy)/(50*total)
    return p[-1],fsum(z)**2/(50*total),reverse,time


def flags(grid):
    assert grid.index.is_monotonic_increasing and grid.index.is_unique and grid.shape[1]==51
    valid=grid.loc[(np.isfinite(grid)&(grid>0)).all(axis=1)]
    f=pd.DataFrame([shape(x) for x in valid.to_numpy(float)],index=valid.index,columns=FLAGS).dropna()
    history=f.expanding(min_periods=22).median().shift()
    return f.gt(history).astype(float).where(history.notna())


def index_flags(end):
    assert end in rvi.ENDS and (FINAL_APPROVED or (EARLY_APPROVED and end in rvi.ENDS[:2]))
    stop=pd.Timestamp(end)+pd.Timedelta(days=1)
    raw=pq.read_table(rvi.ARCHIVE,columns=['begin','end','close'],filters=[
        ('begin','>=','2014-01-01'),('begin','<',stop.strftime('%Y-%m-%d'))]).to_pandas()
    raw['begin']=pd.to_datetime(raw.begin)
    raw['end']=pd.to_datetime(raw.end)
    assert raw.begin.ge('2014-01-01').all() and raw.begin.lt(stop).all()
    ref=pd.read_csv(ROOT/'proverka/rvi470_INDEPENDENT.csv').set_index('end').loc[end]
    got=rvi.inspect(raw)
    for k,v in got.items():
        assert ref[k]==v,(k,v)
    assert got['sha256']==pd.read_csv(ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[end,'sha256']
    valid=raw.loc[raw.end.lt(raw.begin+pd.Timedelta(minutes=10))].set_index('begin')
    d=valid.index.normalize().unique().sort_values()
    stamps=(d.to_numpy()[:,None]+rvi.GRID.to_numpy()).flatten()
    grid=pd.DataFrame(valid.close.reindex(stamps).to_numpy().reshape(-1,51),index=d).dropna()
    assert len(grid)==got['full_days']
    INPUTS[-1]['sha_rvi']=got['sha256']
    return flags(grid)


def read_raw(end):
    previous522.EARLY_APPROVED=EARLY_APPROVED
    previous522.FINAL_APPROVED=FINAL_APPROVED
    raw=previous522.read_raw(end)
    return raw.join(index_flags(end),on='date',validate='many_to_one')


def attach(raw,query):
    result=query.copy()
    state=np.full((len(query),4),np.nan)
    for name,i in query.groupby('ticker').indices.items():
        z=raw.loc[raw.ticker.eq(name)].sort_values('date')
        stop=z.date.searchsorted(query.iloc[i].date,side='left')
        use=stop>0
        state[i[use]]=z[FLAGS].to_numpy()[stop[use]-1]
    result[FLAGS]=state
    return result


def pairs(raw):
    return attach(raw,previous522.pairs(raw))


def states(raw,query):
    return attach(raw,previous522.states(raw,query))


def ids(q):
    i=pd.Index(TICKERS).get_indexer(q.ticker)
    h=pd.Index(H).get_indexer(q.h)
    assert (i>=0).all() and (h>=0).all()
    good=q[FLAGS].notna().all(axis=1).to_numpy()
    o=q[['sO','sI']].to_numpy(int)
    a=q[FLAGS].fillna(0).to_numpy(int)
    group=[]
    for target,m in CELLS:
        base=o[:,target]
        if m:base=base*2+a[:,0]
        if m>=2:base=base*2+a[:,m-1]
        group.append((h*17+i)*8+base)
    return good,group


def fit(p,cutoff):
    v0=control.fit(p,cutoff)
    use=p.tp.lt(cutoff)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)
    use&=~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
    z=p.loc[use]
    f=control.predict(z,v0)[0][:,1]
    observed=z[['O','I']].to_numpy(float)/f[:,None]
    good,ix=ids(z)
    table=[]
    for (target,m),cell in zip(CELLS,ix):
        take=good if m else np.ones(len(cell),bool)
        n=np.bincount(cell[take],minlength=408).reshape(3,17,8)
        r=np.bincount(cell[take],weights=observed[take,target],minlength=408).reshape(3,17,8)
        common=(r.sum(axis=1)+11)/(n.sum(axis=1)+22)
        table.append(((r+22*common[:,None,:])/(n+22)).reshape(-1))
    return v0,np.array(table)


def predict(q,model):
    v0,table=model
    f=control.predict(q,v0)[0][:,1]
    ok,cells=ids(q)
    o,i,od,id_,a,b,c,d=[v[cell] for v,cell in zip(table,cells)]
    C=f*(o+i)
    D=f[:,None]*np.column_stack([od+i,o+id_,od+id_])
    V=f[:,None]*np.column_stack([a+i,o+b,c+d])
    D[~ok]=C[~ok,None]
    V[~ok]=C[~ok,None]
    for v in (C,D,V):
        val=v[q.B.gt(0).to_numpy()]
        assert np.isfinite(val).all() and (val>0).all()
    return V,C,f,D,ok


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
            X,V,q["V0"],D,ok=predict(q,model)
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
                            diagnostics.append(dict(branch=branch,h=h,ticker=ticker,k=k,n=int(idx.sum()),up=up,down=down,available=int(ok[idx].sum()),high=int(q.loc[idx,FLAGS[j+1]].eq(1).sum())))
            print('EARLY',branch,block,flush=True)
    pd.DataFrame(rows).to_csv(OUT/'validation.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'diagnostics.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(OUT/'INPUTS.csv',index=False)


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_524/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_524/REZ.csv').is_file()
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
def forecasts(period,h,n=524):
    assert FINAL_APPROVED and n==524
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H524_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_524/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_524/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[524]=rules
    previous.metrics.audit(524,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[524]=rules;previous.core.binding.retained_baseline(524);previous.metrics.old.rmse_comparison(524)
    for rule in rules:previous.metrics.old.benchmark_tables(524,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_524/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_524.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_524.csv',index=False)
    print('524 CHANNELS PASS; separate method fallbacks verified',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
