"""Перенос риска между соседними расчётными сессиями."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug159_161 import source,run,K,ENDS
from .krug150_152 import sums
from .krug147_149 import active,source as notices,additions,prices,KEY
from .krug255_257 import warmup as prepare


@lru_cache(None)
def calendar(period,h):
    p = source(period,h)
    e = active(notices(ENDS[period]),p.date)
    def value(step):
        j = additions(p[KEY],e,prices(),step)
        return .75*np.mean([j[0],j[1],j.mean(axis=0)],axis=0)
    np.testing.assert_array_equal(value(h),p.D)
    return value(h-1),value(h+1)


def warmup():
    prepare()
    for period in ENDS:
        for h in (1,5,22):
            calendar(period,h)


def move(p,minus,plus,n):
    t = {261:plus,262:minus,263:(plus+minus)/2}[n]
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
        out[f'P{k}'] = p.assign(Dminus=minus,Dplus=plus,shiftW=v,Dnew=new,
                                 **{f'H{n}_P{k}':p.C*(risk+new)})
    return out


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return move(p,*calendar(period,h),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'перенос риска гэпа, идея после full и 2019')
