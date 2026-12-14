"""Independent K189–191 early frozen intraday signals; dividends unchanged."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import json
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked171',Path(__file__).with_name('krugi171_173.py'))
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
metrics=core.a;old=metrics.old;DATA=metrics.DATA;ROOT=metrics.ROOT
RULES={n:('P5','P22','P63') for n in (186,187,188)}
BASE='H152_P22';KEY=['ticker','date','tp','rv'];old.RULES.update(RULES)


@lru_cache(None)
def early_selection(n):
    assert 126<=n<=131
    data=json.loads((ROOT/f'krug_{n}/SELECTION.json').read_text())
    for period,year in [('full',2016),('T2019',2018)]:
        part=data[period];assert part['validation_year']==year
        for record in part['validation']:
            assert pd.Timestamp(record['train']['last_tp'])<pd.Timestamp(f'{year}-01-01')
        for h in (1,5,22):
            model=part['models'][str(h)]
            assert pd.Timestamp(model['last_tp'])<=pd.Timestamp(f'{2016 if period=="full" else 2017}-12-31')
            if period=='T2019':
                chosen=next(r for r in part['validation'] if r['h']==h and r['spec']==part['chosen'])
                assert model==chosen['train'],'No refit on 2018'
    return data


@lru_cache(None)
def signal_bank(period,h):
    base=metrics.prior(period,h)['P22'];parts=[]
    for n in range(126,132):
        model=early_selection(n)['T2019' if period=='T2019' else 'full']['models'][str(h)]
        assert pd.Timestamp(model['last_tp'])<base.date.min()
        path=DATA/f'krug_{n}/H{n}_V_{period}_h{h}.parquet'
        filters=[('date','<=',pd.Timestamp('2026-02-03')),('tp','<=',pd.Timestamp('2026-02-03'))] if period=='extended' else None
        p=pd.read_parquet(path,columns=KEY+['S'],filters=filters).sort_values(['ticker','date']).reset_index(drop=True)
        pd.testing.assert_frame_equal(p[KEY],base[KEY],check_exact=True)
        parts.append(p.S.to_numpy())
    return np.column_stack(parts)


def transform(signals,L,n):
    S=np.asarray(signals,float);L=np.asarray(L,float)
    assert S.ndim==2 and S.shape[1]==6 and len(S)==len(L)
    assert np.isfinite(L).all() and (L>0).all()
    if np.isinf(S).any() or np.any(S<=0):raise ValueError('Nonpositive or infinite frozen S')
    S=np.where(np.isnan(S),L[:,None],S)
    r=np.clip(np.log(S/L[:,None]),-2,2)
    if n==186:return r[:,:3]
    if n==187:return r[:,3:]
    return r[:,:3]-r[:,3:]


def forecast(base,B):
    risk=base.M*(base.w*base.f_harj+(1-base.w)*base.L)
    return base.C*(risk*np.exp(B)+base.D)


@lru_cache(None)
def design(period,h,n):
    base=metrics.prior(period,h)['P22']
    return transform(signal_bank(period,h),base.L,n)


def forecasts(period,h,n):
    base=metrics.prior(period,h)['P22'];x=design(period,h,n);out={}
    for rule in RULES[n]:
        p=base.copy();B,beta=core.regression(base,x,base,x,int(rule[1:]))
        p[['x1','x2','x3']]=x;p[['b1','b2','b3']]=beta;p['B']=B
        p[f'H{n}_{rule}']=forecast(p,B);out[rule]=p
    return out


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'x1','x2','x3','b1','b2','b3','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
    old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:old.benchmark_tables(n,rule)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('n',nargs='*',type=int,choices=RULES)
    parser.add_argument('--no-benchmarks',action='store_true');args=parser.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
