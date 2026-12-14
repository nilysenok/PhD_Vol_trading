"""Дата расчёта по уведомлению и опубликованные сессии по бумаге."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug261_263 import source,prepare,active,notices,ENDS,K,KEY,prices,sums,run
from .krug147_149 import shift,attach_prices
from .g005_outputs import DATA


def jump(keys,e,quotes,pf,fixed):
    due = shift(e.record,np.where(e.date.lt('2023-07-31'),-1,0),fixed)
    e = e.merge(keys.assign(PF=pf),on=KEY,how='left',validate='many_to_one',sort=False)
    hits = e[e.PF.eq(due)]
    cash = hits.groupby(KEY).cash.sum().reindex(pd.MultiIndex.from_frame(keys),fill_value=0.).to_numpy()
    if ((cash>0)&~quotes.price_date.lt(keys.date)).any():
        raise ValueError('Граница цены')
    y = np.divide(cash,quotes.close.to_numpy(),out=np.zeros(len(keys)),where=cash>0)
    if not ((y>=0)&(y<1)).all():
        raise ValueError('Единицы')
    return y*y


@lru_cache(None)
def calendar(period,h):
    p = source(period,h)
    ref = pd.read_parquet(DATA/f'krug_84/H84_A_{period}_h{h}.parquet',columns=KEY+['Q','Q_fixed'])
    pd.testing.assert_frame_equal(p[KEY],ref[KEY],check_exact=True)
    pf = ref.Q.where(ref.date.ge('2025-03-01'),ref.Q_fixed)
    e = active(notices(ENDS[period]),p.date)
    price = attach_prices(p[KEY],prices())
    return pf,*[jump(p[KEY],e,price,pf,r) for r in (False,True)]


def warmup():
    prepare()
    for period in ENDS:
        for h in (1,5,22):
            calendar(period,h)


def move(p,pf,x,y,n):
    t = .75*{270:x,271:y,272:(x+y)/2}[n]
    a = p.C*(t-p.D)/p.H152_P22
    terms = dict(g=a*((p.rv/p.H152_P22).clip(1/8,8)-1),H=a*a)
    g,H = sums(p,terms)
    u,c = sums(p,terms,('ticker',))
    d = g/(17+H)
    risk = p.M*((1-p.w)*p.L+p.w*p.f_harj)
    out = {}
    for k in K:
        v = np.clip((u+k*d)/(k+c),0,1)
        new = p.D+v*(t-p.D)
        out[f'P{k}'] = p.assign(PF=pf,J=t,shiftW=v,Dnew=new,
                                 **{f'H{n}_P{k}':p.C*(risk+new)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return move(p,*calendar(period,h),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'совместный календарь DVCA, идея после full и 2019')
