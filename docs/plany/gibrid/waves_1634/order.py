"""Minimum number of thresholds for measurable first-morning risk scores."""
from pathlib import Path
from itertools import combinations
import os,sys
import numpy as np
import pandas as pd
from . import projection,pathdata,clockdata,screen,verify_order
from .bank import HERE,N,restore,ref


def feasibility():
    t=pd.read_csv(HERE/'scale.csv')
    keys=sorted(t.loc[(t.status==1)&t.block.str.startswith('T2019')&~t.block.str.contains('2015Q1'),'block'])
    assert len(keys)==8
    groups={(v,):1 for v in keys}
    for r in pd.read_csv(HERE/'common.csv').itertuples():
        if r.left in keys and r.right in keys:
            groups[tuple(sorted([r.left,r.right]))]=r.status
    for r in pd.read_csv(HERE/'regime_groups.csv').itertuples():
        groups[tuple(sorted(r.quarters.split()))]=r.status
    for k in range(3,9):
        for group in combinations(keys,k):
            if group not in groups:
                assert any(groups[t]<0 for t in combinations(group,k-1))
                groups[group]=-1
    assert len(groups)==255
    return keys,groups


def need(values,group,minimum):
    order=sorted(values,key=values.get)
    costs=[0]+[9]*len(values)
    for stop in range(1,len(order)+1):
        for start in range(stop):
            if start and values[order[start]]==values[order[start-1]]:
                continue
            if group[tuple(sorted(order[start:stop]))]>=minimum:
                costs[stop]=min(costs[stop],1+costs[start])
    return costs[-1]


def columns(x,alternate):
    day=x['s'][:1]
    a=x['J2' if alternate else 'J'][0]
    rows={}
    for i,name in enumerate(N):
        u=np.log(x['V'][i,0]/a)
        funcs=dict(level=u.mean(),median=np.median(u),dispersion=u.std(),
                   absmean=abs(u).mean(),range=u.max()-u.min(),votes=(u>1e-10).mean(),
                   upper=u.max(),lower=u.min())
        for label,v in funcs.items():
            rows[name,label]=v
    for label,fun in [('path',pathdata.lag),('clock',clockdata.lag),('projection',projection.lag)]:
        arr=fun(day,alternate)
        if label=='projection':
            arr=np.nan_to_num(arr[2])
        for i,k in enumerate(arr):
            rows[label,str(i)+'_mean']=k.mean()
            rows[label,str(i)+'_std']=k.std()
    assert len(rows)==220 and np.isfinite(list(rows.values())).all()
    return {k:round(float(v),8) for k,v in rows.items()}


def run(write):
    for name in ('ORDER.md','verify_order.py','order.py','regime_groups.csv','regime_limit.csv'):
        ref.frozen(HERE/name)
    keys,groups=feasibility()
    data=restore(Path(os.environ['GIBRID_CACHE']))
    series={k:columns(data[k],False) for k in keys}
    assert series=={k:columns(data[k],True) for k in keys}
    out=[]
    for src,var in series[keys[0]]:
        vals={k:series[k][src,var] for k in keys}
        low,high=[need(vals,groups,i) for i in [0,1]]
        assert (low,high)==verify_order.limits(vals)
        out.append(dict(source=src,score=var,distinct=len(set(vals.values())),lower=low,upper=high))
    t=pd.DataFrame(out)
    print(t.groupby(['lower','upper']).size())
    print(t[t.lower==3].to_string(index=False)[:640])
    screen.save(HERE/'order.csv',t,write)


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
