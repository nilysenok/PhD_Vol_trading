"""Проверка добавочной информации формы торгового дня на ранней истории."""
from functools import lru_cache
import hashlib
import json
import sys
import subprocess

import numpy as np
import pandas as pd

from .krug159_161 import source,warmup,ENDS,K,run
from .krug273_275 import regress
from .krug342_344 import history,features
from .state66 import training
from .select66 import signal,split,ROOT
from .krug123_125 import robust_fit
from .round_card import card_path
from .round_report import save

PATH = ROOT/'early_345/CHOICE.json'
COLS = ['center','width','maxshare']


@lru_cache(None)
def tables(end,tickers):
    return [pd.concat({t:history(end,t)[n] for t in tickers},axis=1).sort_index()
            for n in range(342,345)]


def inputs(p,h,end):
    blocks = []
    for table in tables(end,tuple(sorted(p.ticker.unique()))):
        q,x = features(p,h,table)
        if blocks:
            pd.testing.assert_series_equal(q.source_date,dates)
        dates = q.source_date
        blocks.append(x)
    return q,np.stack(blocks,axis=1)


def early(year,h):
    end = f'{year}-12-31'
    p = training(end,h)
    p = p[p.date.ge('2014-01-01')].reset_index(drop=True)
    q,x = inputs(p,h,end)
    train,val = split(q,year,345)
    if min(train.ticker.nunique(),val.ticker.nunique())!=17:
        raise ValueError('Состав')
    def score(frame,model):
        z = frame.y/signal(frame,model)
        return float((z-1-np.log(z)).groupby(frame.ticker).mean().mean())
    base = score(val,robust_fit(train,[]))
    result = {}
    for i in range(3):
        q[COLS] = x[:,:,i]
        tr,va = split(q,year,345+i)
        fit = robust_fit(tr,COLS)
        loss = score(va,fit)
        result[str(345+i)] = dict(base=base,augmented=loss,active=loss<base,
            ntrain=len(tr),nval=len(va),first_val=str(va.date.min().date()),
            last_train=fit['last_tp'],mean=fit['mean'][-3:],scale=fit['scale'][-3:])
    return result


def digest():
    return hashlib.sha256(card_path(345).read_bytes()).hexdigest()


def select(check):
    if not check and PATH.exists():
        raise FileExistsError(PATH)
    body = {period:{str(h):early(year,h) for h in (1,5,22)}
            for period,year in [('full',2016),('T2019',2018)]}
    for key,values in body.items():
        print(key,{h:[n for n,s in row.items() if s['active']] for h,row in values.items()})
    body['card'] = digest()
    PATH.parent.mkdir(exist_ok=True)
    save(PATH,json.dumps(body,indent=2,allow_nan=False)+'\n',check)


def transform(x,choice):
    if not choice['active']:
        return np.zeros_like(x)
    y = ((x-choice['mean'])/choice['scale']).clip(-5,5)
    y[~x.any(axis=1)] = 0.
    return y


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q,x = inputs(p,h,ENDS[period])
    sel = json.loads(PATH.read_text())
    rule = sel['T2019' if period=='T2019' else 'full'][str(h)][str(n)]
    return regress(q,transform(x[:,:,n-345],rule),n)


if __name__=='__main__':
    select('--check' in sys.argv)


def execute(n,check):
    root = ROOT.parents[2]
    buf = subprocess.check_output(['git','show','HEAD:'+str(PATH.relative_to(root))],cwd=root)
    if buf!=PATH.read_bytes() or json.loads(buf)['card']!=digest():
        raise ValueError('Выбор не закреплён')
    run(n,check,[f'P{k}' for k in K],calculate,'ранний отбор формы дня, после full и 2019')
