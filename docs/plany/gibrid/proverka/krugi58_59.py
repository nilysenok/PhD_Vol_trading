"""Independent analytic minorants for grouped diagnostic mixtures."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('p57',Path(__file__).with_name('krug57.py'))
p57=importlib.util.module_from_spec(spec);spec.loader.exec_module(p57)
ROOT=p57.ROOT


def minorants(forecasts,actual):
    y=np.asarray(actual)[:,None];middle=np.median(forecasts,axis=1,keepdims=True)
    yield 'A',np.log(forecasts/y)-1+y*(2/middle-forecasts/(middle*middle))
    yield 'G',(1-y/middle)*np.log(forecasts/middle)+y/middle+np.log(middle/y)-1
    yield 'H',(y-middle)/forecasts+np.log(middle/y)


def grouped_bounds(p,forecasts,n):
    if n==58:groups=list(p.groupby('date',sort=False).indices.values())
    elif n==59:groups=list(p.groupby(['ticker',p.date.dt.year,p.date.dt.month],sort=False).indices.values())
    else:raise ValueError(n)
    assert p.ticker.nunique()==17
    weight=1/(17*p.groupby('ticker').ticker.transform('size').to_numpy())
    rowfloor=p57.c54.minimum_loss(p.rv,forecasts.min(axis=1),forecasts.max(axis=1))
    for kind,matrix in minorants(forecasts,p.rv):
        total=0.
        for indices in groups:
            guaranteed=np.sum(weight[indices]*rowfloor[indices])
            linear=np.sum(weight[indices,None]*matrix[indices,:],axis=0).min()
            total+=max(float(guaranteed),float(linear))
        assert total+1e-11>=np.sum(weight*rowfloor)
        yield kind,total,len(groups)


def audit(n):
    root=ROOT/f'krug_{n}';rez=pd.read_csv(root/'REZ.csv').set_index(['period','h','pravilo'])
    for period in ('full','T2019'):
        for h in (1,5,22):
            p,forecasts,_=p57.published(period,h)
            for kind,value,count in grouped_bounds(p,forecasts,n):
                row=rez.loc[(period,h,f'LB{n}_{kind}')]
                np.testing.assert_allclose(value,row.m17,rtol=1e-11,atol=1e-13)
                assert row.target==p57.c54.GOALS[period][h]
                assert row.groups==count and row.n==len(p) and row.diagnostic_only
                np.testing.assert_allclose(value-row.target,row.gap,rtol=1e-11,atol=1e-13)
                assert row.blocked==bool(value-row.target>1e-10)
    pop=pd.read_csv(root/f'POPYTKI_k{n}.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}.csv')
    assert len(pop)==len(opened)==18 and opened.vid.eq('диагностическая нижняя граница').all()
    joined=pop.merge(rez.reset_index().rename(columns={'h':'gorizont'}),on=['period','gorizont','pravilo'],validate='one_to_one')
    np.testing.assert_array_equal(joined.m17_x,joined.m17_y)
    assert not (p57.DATA/f'krug_{n}').exists() and not (root/'ZNACH.csv').exists()
    print(n,'18 analytic grouped lower bounds, groups/rowweights/diagnostic registries:PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [58,59]:audit(n)
