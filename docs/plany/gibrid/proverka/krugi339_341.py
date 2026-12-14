"""Independent K342–344 daily risk-share concentration and migration."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked333',Path(__file__).with_name('krugi333_335.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
UNIVERSE,ENDS=old.UNIVERSE,old.ENDS
RULES={n:('P5','P22','P63') for n in (339,340,341)}
metrics.old.RULES.update(RULES)
NUMERICAL=[]


def vector(relative):
    weight=1+relative.dropna();assert weight.shape[1]==17
    share=weight.div(weight.sum(axis=1),axis=0)
    local=np.log(17*share)
    concentration=(share*local).sum(axis=1)/np.log(17)
    global_part=local.mul(0).add(concentration,axis=0)
    return global_part,local,local.mul(concentration,axis=0)


def transform(raw,n):
    p=raw.loc[raw.date.ge('2014-01-01')].copy();assert p.ticker.isin(UNIVERSE).all()
    assert not p.duplicated(['ticker','date']).any()
    rv=p.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(UNIVERSE)).sort_index()
    jump=p.pivot(index='date',columns='ticker',values='jump').reindex(index=rv.index,columns=list(UNIVERSE))
    good=np.isfinite(rv).all(axis=1)&rv.gt(0).all(axis=1)&np.isfinite(jump).all(axis=1)&jump.ge(0).all(axis=1)&jump.le(rv).all(axis=1)
    rv=rv.loc[good];jump=jump.loc[good]
    V=rv.rolling(22,min_periods=22).median().shift(1)
    normal=vector((rv-jump)/V);shocks=vector(jump/V)
    if n==339:return normal
    if n==340:return shocks
    assert n==341
    return tuple(b-a for a,b in zip(normal,shocks))


def features(query,parts,h):
    index=parts[0].index;position=index.searchsorted(query.date,side='left')
    columns=parts[0].columns.get_indexer(query.ticker);assert (columns>=0).all()
    source=np.full(len(query),np.datetime64('NaT'),dtype='datetime64[ns]');present=position>0
    source[present]=index.to_numpy()[position[present]-1]
    eligible=position>=h;x=np.zeros((len(query),3))
    for j,part in enumerate(parts):
        pd.testing.assert_index_equal(part.index,index);pd.testing.assert_index_equal(part.columns,parts[0].columns)
        rolling=part.rolling(h,min_periods=h).mean().to_numpy()
        x[eligible,j]=rolling[position[eligible]-1,columns[eligible]]
    assert np.isfinite(x).all() and (source[present]<query.date.to_numpy()[present]).all()
    return np.clip(x,-2,2),source


@lru_cache(None)
def history(period,n):
    raw=old.old.old.label_source(ENDS[period]);assert raw.date.le(ENDS[period]).all()
    return transform(raw,n)


@lru_cache(None)
def forecasts(period,h,n):
    base=old.old.frozen(period,h);x,date=features(base,history(period,n),h);out={}
    for rule in RULES[n]:
        p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B;p['source_date']=date
        name=f'H{n}_{rule}';p[name]=p.C*(p.M*(p.w*p.f_harj+(1-p.w)*p.L)*np.exp(B)+p.D)
        stored=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
        pd.testing.assert_series_equal(p.source_date,stored.source_date,check_names=False,check_exact=True)
        for col in ('x1','x2','x3','b1','b2','b3','B',name):np.testing.assert_allclose(p[col],stored[col],rtol=1e-12,atol=1e-14,err_msg=col)
        for j in range(3):
            sx=stored[f'x{j+1}'].to_numpy();sb=stored[f'b{j+1}'].to_numpy()
            NUMERICAL.append(dict(round=n,period=period,h=h,rule=rule,channel=f'x{j+1}',mean_abs_x=float(abs(x[:,j]).mean()),
                mean_abs_x_frozen=float(abs(sx).mean()),max_dx=float(abs(x[:,j]-sx).max()),max_db=float(abs(beta[:,j]-sb).max()),
                mean_abs_xb=float(abs(x[:,j]*beta[:,j]).mean()),mean_abs_xb_frozen=float(abs(sx*sb).mean()),
                zero_pattern_diff=int(((x[:,j]==0)!=(sx==0)).sum()),opposite_sign=int(((x[:,j]*sx)<0).sum()),
                max_forecast_diff=float(abs(p[name]-stored[name]).max()),rows=len(p)))
        out[rule]=p
    return out


def channels(n):
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h,n)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();saved=pd.read_csv(ROOT/f'deep_{n}/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,saved.index);np.testing.assert_allclose(own.to_numpy(),saved[['mean_x','mean_abs']].to_numpy(),rtol=1e-12,atol=1e-14)
    print(n,'CHANNELS: mean|x| and mean|x*b| all3 horizons before clipping PASS',flush=True)


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n);metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)
    channels(n);pd.DataFrame([r for r in NUMERICAL if r['round']==n]).to_csv(ROOT/f'proverka/CONCENTRATION_NUMERICS_{n}.csv',index=False)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES);p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
    for n in args.n or [339]:audit(n,not args.no_benchmarks)
