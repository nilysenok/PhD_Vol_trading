"""Independent K333–335 direct horizon-separated transitions, no powers."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked327',Path(__file__).with_name('krugi327_329.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (330,331,332)}
metrics.old.RULES.update(RULES)
NUMERICAL=[]


def probabilities(s,h):
    s=np.asarray(s,dtype=np.int64);assert ((s>=0)&(s<=3)).all();lag=h+1
    count=np.zeros((s.shape[1],4,4),dtype=np.int64);out=np.empty((len(s),s.shape[1],4,4))
    for t in range(len(s)):
        if t>=lag:
            for i in range(s.shape[1]):count[i,s[t-lag,i],s[t,i]]+=1
        market=count.sum(axis=0);prior=(market+1)/(market.sum(axis=1,keepdims=True)+4)
        out[t]=(count+17*prior)/(count.sum(axis=2,keepdims=True)+17)
    np.testing.assert_allclose(out.sum(axis=-1),1.,rtol=0,atol=2e-15)
    return out


def contrast(matrix,now):
    selected=matrix[np.arange(len(now)),now];reference=matrix[:,0]
    def endpoints(row):return np.column_stack([row[:,2]+row[:,3],row[:,1]+row[:,3],row[:,3]])
    return endpoints(selected)-endpoints(reference)


def features(query,table,prob):
    pos=table.index.searchsorted(query.date,side='left')-1;valid=pos>=0
    source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');now=np.full(len(query),-1,dtype=np.int64);x=np.zeros((len(query),3))
    columns=table.columns.get_indexer(query.ticker);assert (columns>=0).all()
    source[valid]=table.index.to_numpy()[pos[valid]];now[valid]=table.to_numpy()[pos[valid],columns[valid]]
    for t in np.unique(pos[valid]):
        rows=np.flatnonzero(pos==t);all_x=contrast(prob[t],table.to_numpy()[t]);x[rows]=all_x[columns[rows]]
    assert np.isfinite(x).all() and (source[valid]<query.date.to_numpy()[valid]).all()
    return x,source,now


@lru_cache(None)
def history(period,n,h):
    raw=old.old.old.label_source(old.ENDS[period]);assert raw.date.le(old.ENDS[period]).all()
    table=old.states(raw,n-3);return table,probabilities(table.to_numpy(),h)


@lru_cache(None)
def forecasts(period,h,n):
    base=old.old.frozen(period,h);table,prob=history(period,n,h);x,date,now=features(base,table,prob);out={}
    for rule in RULES[n]:
        p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date;p['stateNow']=now
        name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
        stored=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
        pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
        np.testing.assert_array_equal(p.stateNow,stored.stateNow)
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14,err_msg=col)
        for j in range(3):
            sx=stored[f'x{j+1}'].to_numpy();sb=stored[f'b{j+1}'].to_numpy()
            NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j+1}',mean_abs_x=float(abs(x[:,j]).mean()),
                mean_abs_x_frozen=float(abs(sx).mean()),max_dx=float(abs(x[:,j]-sx).max()),max_db=float(abs(beta[:,j]-sb).max()),
                mean_abs_xb=float(abs(x[:,j]*beta[:,j]).mean()),mean_abs_xb_frozen=float(abs(sx*sb).mean()),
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
    channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/DIRECT_MEMORY_NUMERICS_{n}.csv',index=False)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('n',nargs='*',type=int,choices=RULES);cli.add_argument('--no-benchmarks',action='store_true');args=cli.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
