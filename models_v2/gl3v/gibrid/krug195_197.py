"""Начальный масштаб индивидуальной ошибки из ранней валидации."""
import argparse
import json
import subprocess
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug123_125 import training
from .select66 import signal,split
from .krug150_152 import K,sums
from .krug159_161 import source,warmup as load_source
from .g005_outputs import ROOT,run,write_csv

FILE = ROOT/'PRIORS_195_197.csv'


def valid(period,h):
    year = 2018 if period=='T2019' else 2016
    frame = None
    for i in range(126,132):
        choice = json.loads((ROOT/f'krug_{i}/SELECTION.json').read_text())[period]
        rec, = [r for r in choice['validation'] if r['spec']==choice['chosen'] and r['h']==h]
        model = rec['train']
        t,v = split(training(f'{year}-12-31',h,i),year,i)
        if (len(v)!=rec['n'] or len(t)!=model['count'] or t.tp.max()!=pd.Timestamp(model['last_tp'])
                or not t.tp.max()<v.date.min() or choice['validation_year']!=year):
            raise ValueError('Граница валидации')
        pred = signal(v,model)
        z = v.y/pred
        score = (z-1-np.log(z)).groupby(v.ticker).mean().mean()
        np.testing.assert_allclose(score,rec['m17'],rtol=0,atol=1.e-12)
        keys = v[['ticker','date','tp','y']]
        if frame is None:
            frame = keys.copy()
        pd.testing.assert_frame_equal(frame[keys.columns],keys,check_exact=True)
        frame[i] = pred
    return frame


def scale(v,n):
    cols = [126,127,128] if n==195 else [129,130,131]
    r = v.y/np.exp(np.log(v[cols]).mean(axis=1))
    if n==197:
        by = r.groupby(v.tp)
        r = r/by.transform('median').where(by.transform('count')>=12,1.)
    r = r.clip(1/8,8)
    g = r.groupby(v.ticker)
    q = (g.sum()+63*r.mean())/(g.size()+63)
    return (q/q.mean()).rename('q').reset_index()


def prepare(check):
    rows = []
    for period in ('full','T2019'):
        for h in (1,5,22):
            v = valid(period,h)
            for n in (195,196,197):
                rows.append(scale(v,n).assign(period=period,h=h,n=n))
    out = pd.concat(rows,ignore_index=True)
    if len(out)!=306 or not (np.isfinite(out.q)&(out.q>0)).all():
        raise ValueError('Априорные коэффициенты')
    write_csv(FILE,out,check)
    print('306 priors verified')


@lru_cache(None)
def priors():
    repo = ROOT.parents[2]
    if subprocess.check_output(['git','show','HEAD:'+str(FILE.relative_to(repo))],cwd=repo)!=FILE.read_bytes():
        raise ValueError('Оценки не зафиксированы')
    return pd.read_csv(FILE).set_index(['period','h','n','ticker']).q.sort_index()


def warmup():
    priors()
    load_source()


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q = p.ticker.map(priors().loc[('T2019' if period=='T2019' else 'full',h,n)])
    s,c = sums(p,dict(e=(p.rv/p.H152_P22).clip(1/8,8),n=1.),('ticker',))
    result = {}
    for k in K:
        u = (s+k*q)/(c+k)
        result[f'P{k}'] = p.assign(q=q,U=u,**{f'H{n}_P{k}':p.H152_P22*np.sqrt(u)})
    return result


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'масштаб валидации, идея после full и 2019')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    prepare(parser.parse_args().check)
