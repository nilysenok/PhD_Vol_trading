"""Independent K330–332 four-state Markov memory, direct count updates."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked318',Path(__file__).with_name('krugi318_320.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (327,328,329)}
ENDS=old.ENDS;UNIVERSE=old.UNIVERSE
metrics.old.RULES.update(RULES)
NUMERICAL=[]


def states(raw,n,universe=UNIVERSE):
    p=raw.loc[raw.date.ge('2014-01-01')].copy();assert set(p.ticker)<=set(universe)
    assert not p.duplicated(['ticker','date']).any()
    rv=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(universe)).sort_index()
    jump=p.pivot(index='date',columns='ticker',values='jump').reindex(index=rv.index,columns=list(universe))
    good=np.isfinite(rv).all(axis=1)&rv.gt(0).all(axis=1)&np.isfinite(jump).all(axis=1)
    rv=rv.loc[good];jump=jump.loc[good]
    L=np.array([rv.to_numpy()[j]>np.median(rv.to_numpy()[j-22:j],axis=0) for j in range(22,len(rv))],dtype=np.int64).reshape(-1,len(universe))
    index=rv.index[22:]
    if n==327:return pd.DataFrame(2*L[1:]+L[:-1],index=index[1:],columns=list(universe))
    if n==328:
        J=jump.loc[index].to_numpy()>=rv.loc[index].to_numpy()/2
        return pd.DataFrame(2*L+J,index=index,columns=list(universe))
    assert n==329
    market=(L.sum(axis=1)>len(universe)/2).astype(np.int64)
    return pd.DataFrame(2*L+market[:,None],index=index,columns=list(universe))


def probabilities(s):
    s=np.asarray(s,dtype=np.int64);assert ((s>=0)&(s<=3)).all()
    counts=np.zeros((s.shape[1],4,4),dtype=np.int64);out=np.empty((len(s),s.shape[1],4,4))
    for t in range(len(s)):
        if t:
            for i in range(s.shape[1]):counts[i,s[t-1,i],s[t,i]]+=1
        market=counts.sum(axis=0)
        pooled=(market+1)/(market.sum(axis=1,keepdims=True)+4)
        out[t]=(counts+17*pooled)/(counts.sum(axis=2,keepdims=True)+17)
    np.testing.assert_allclose(out.sum(axis=-1),1.,rtol=0,atol=2e-15)
    return out


def contrast(matrix,now,h):
    # Deliberately use successive multiplication rather than binary matrix_power.
    result=np.broadcast_to(np.eye(4),matrix.shape).copy()
    for _ in range(h+1):result=result@matrix
    selected=result[np.arange(len(now)),now]
    reference=result[:,0]
    def endpoints(row):return np.column_stack([row[:,2]+row[:,3],row[:,1]+row[:,3],row[:,3]])
    return endpoints(selected)-endpoints(reference)


def features(query,table,prob,h):
    pos=table.index.searchsorted(query.date,side='left')-1
    source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');now=np.full(len(query),-1,dtype=np.int64);x=np.zeros((len(query),3))
    columns=table.columns.get_indexer(query.ticker);assert (columns>=0).all()
    valid=pos>=0
    source[valid]=table.index.to_numpy()[pos[valid]];now[valid]=table.to_numpy()[pos[valid],columns[valid]]
    for t in np.unique(pos[valid]):
        rows=np.flatnonzero(pos==t);all_x=contrast(prob[t],table.to_numpy()[t],h)
        x[rows]=all_x[columns[rows]]
    assert np.isfinite(x).all() and (source[valid]<query.date.to_numpy()[valid]).all()
    return x,source,now


@lru_cache(None)
def history(period,n):
    raw=old.old.label_source(ENDS[period]);assert raw.date.le(ENDS[period]).all()
    table=states(raw,n);return table,probabilities(table.to_numpy())


@lru_cache(None)
def forecasts(period,h,n):
    base=old.frozen(period,h);table,prob=history(period,n);x,date,now=features(base,table,prob,h);out={}
    for rule in RULES[n]:
        p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date;p['stateNow']=now
        name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
        stored=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
        pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
        np.testing.assert_array_equal(p.stateNow,stored.stateNow)
        # Original tolerances, no relaxation for near-zero memory.
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14,err_msg=col)
        for j in range(3):
            sx=stored[f'x{j+1}'].to_numpy();sb=stored[f'b{j+1}'].to_numpy()
            NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j+1}',mean_abs_x=float(abs(x[:,j]).mean()),
                mean_abs_x_frozen=float(abs(sx).mean()),max_dx=float(abs(x[:,j]-sx).max()),max_db=float(abs(beta[:,j]-sb).max()),
                mean_abs_xb=float(abs(x[:,j]*beta[:,j]).mean()),mean_abs_xb_frozen=float(abs(sx*sb).mean()),
                zero_pattern_diff=int(((x[:,j]==0)!=(sx==0)).sum()),opposite_sign=int(((x[:,j]*sx)<0).sum()),
                max_forecast_diff=float(abs(p[name]-stored[name]).max()),frozen_equal_base=int(stored[name].eq(stored[BASE]).sum()),rows=len(p)))
        out[rule]=p
    return out


def channels(n):
    expected=[]
    for h in (1,5,22):
        p=forecasts('T2019',h,n)['P22']
        for j in (1,2,3):expected.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    stored=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
    own=pd.DataFrame(expected).set_index(['h','channel']).sort_index();pd.testing.assert_index_equal(own.index,stored.index)
    np.testing.assert_allclose(own.to_numpy(),stored[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
    print(n,'CHANNELS: all3 horizons, mean|x| and mean|x*b| before clipping PASS',flush=True)


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
    channels(n)
    pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/MEMORY_NUMERICS_{n}.csv',index=False)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('n',nargs='*',type=int,choices=RULES);cli.add_argument('--no-benchmarks',action='store_true');args=cli.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
