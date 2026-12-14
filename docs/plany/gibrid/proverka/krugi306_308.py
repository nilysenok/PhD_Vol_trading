"""Independent K309–311 centred transition contrasts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked303',Path(__file__).with_name('krugi303_305.py'))
old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
metrics,core,ROOT,DATA,BASE=old.metrics,old.core,old.ROOT,old.DATA,old.BASE
RULES={n:('P5','P22','P63') for n in (306,307,308)}
LAGS={306:1,307:5,308:22}
metrics.old.RULES.update(RULES)


def counts(history,groups,query,query_groups):
    result=np.zeros(len(query),dtype=int)
    for (ticker,group),ix in query.assign(_group=query_groups).groupby(['ticker','_group'],sort=False).indices.items():
        rows=np.flatnonzero((history.ticker.to_numpy()==ticker)&(groups==group))
        tp=np.sort(history.tp.to_numpy()[rows])
        result[ix]=np.searchsorted(tp,query.iloc[ix].date.to_numpy(),side='left')
    return result


def bounded_contrast(u,r,groups,number):
    value=np.clip(np.log1p(u)-np.log1p(r),-np.log(2),np.log(2))
    return np.where((groups>=32)|(number==0),0.,value)


def contrast(history,groups,query,query_groups,k):
    _,u,_=old.update(history,groups,query,query_groups,k)
    _,r,_=old.update(history,history.state.to_numpy(int),query,query.state.to_numpy(int),k)
    number=counts(history,groups,query,query_groups)
    return u,r,bounded_contrast(u,r,query_groups,number)


def forecasts(period,h,n):
    base=old.old.frozen(period,h);h1=old.old.frozen(period,1);groups=old.transition(h1,base,LAGS[n]);out={}
    for rule in RULES[n]:
        p=base.copy();p['Sgroup']=groups
        p['deltaI'],p['refI'],p['B']=contrast(base,groups,base,groups,int(rule[1:]))
        p[f'H{n}_{rule}']=old.forecast(p,p.B.to_numpy());out[rule]=p
    return out


def audit(n,benchmarks=True):
    metrics.audit(n,predict=forecasts,rules=RULES[n],extra_columns=(BASE,'Sgroup','deltaI','refI','B'))
    core.binding.RULES[n]=RULES[n];core.binding.retained_baseline(n)
    metrics.old.rmse_comparison(n)
    if benchmarks:
        for rule in RULES[n]:metrics.old.benchmark_tables(n,rule)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('n',nargs='*',type=int,choices=RULES)
    p.add_argument('--no-benchmarks',action='store_true');args=p.parse_args()
    for n in args.n or RULES:audit(n,not args.no_benchmarks)
