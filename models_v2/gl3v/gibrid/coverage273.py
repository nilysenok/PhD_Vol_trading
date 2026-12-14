"""Охват сигналов и вклад строк в M17 без открытия новых прогнозов."""
import argparse
import numpy as np
import pandas as pd

from .krug150_152 import K,sums,ENDS
from .krug159_161 import source
from .g005_outputs import ROOT,DATA
from .round_report import save

X = ['x1','x2','x3']


def repeated(z):
    live = z[X].to_numpy()!=0
    before = sums(z,live.astype(float),('ticker',)).T
    return live.any(axis=1),((before>0)&live).any(axis=1)


def report():
    rows = []
    baseline = pd.read_csv(ROOT/'krug_152/REZ.csv').query("pravilo=='H152_P22'").set_index(['period','h'])
    for n in range(273,282):
        values = pd.read_csv(ROOT/f'krug_{n}/REZ.csv').set_index(['period','h','pravilo'])
        for period in ENDS:
            for h in (1,5,22):
                base = source(period,h)
                for k in K:
                    name = f'H{n}_P{k}'
                    z = pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet')
                    pd.testing.assert_frame_equal(z[base.columns],base,check_exact=True)
                    if k==K[0]:
                        inputs = z[X]
                        live,prior = repeated(z)
                    pd.testing.assert_frame_equal(z[X],inputs,check_exact=True)
                    mask = z.B.abs()>1.e-12
                    if (mask&~live).any():
                        raise ValueError('Изменение без сигнала')
                    def loss(f):
                        u = z.rv/f
                        return u-1-np.log(u)
                    diff = loss(z[name])-loss(z.H152_P22)
                    def mean(d):
                        return d.groupby(z.ticker).mean().mean()
                    target = values.loc[(period,h,name),'m17']-baseline.loc[(period,h),'m17']
                    np.testing.assert_allclose(mean(diff),target,rtol=0,atol=1.e-13)
                    rows.append(dict(rule=name,period=period,h=h,rows=len(z),signals=live.sum(),
                                     papers=z.ticker[live].nunique(),with_history=prior.sum(),
                                     changed=mask.sum(),delta=mean(diff),part=mean(diff.where(mask,0.))))
    return pd.DataFrame(rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check',action='store_true')
    save(ROOT/'COVERAGE_273_281.csv',report().to_csv(index=False),cli.parse_args().check)
