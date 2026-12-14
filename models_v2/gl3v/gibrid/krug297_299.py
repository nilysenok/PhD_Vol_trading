"""Совместное действие публикации плана и состояния бумаги."""
import pandas as pd
from .krug279_281 import events,warmup,source,regress,run,K,news


def interaction(p,e,n):
    plans = e[e.kind.isin([279,280])].assign(kind=279)
    bit = n-296
    active = (p.state.to_numpy() & bit)==bit
    return news(p,plans,279)*active[:,None]


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,interaction(p,events(),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'состояние при объявлении, идея после full и 2019')
