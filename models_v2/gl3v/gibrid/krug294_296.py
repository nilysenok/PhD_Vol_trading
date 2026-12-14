"""Последовательность изменений опубликованных планов."""
import numpy as np
import pandas as pd

from .krug279_281 import events,warmup,source,regress,run,K,news


def revisions(e):
    a = e[e.kind.isin([279,280])].sort_values("known").copy()
    groups = a.groupby(["isin","ref"])
    prev = groups.plan.shift()
    recent = a.known.sub(groups.known.shift(2)).le(pd.Timedelta(days=21))
    a["kind"] = np.where(a.plan.ne(prev),294,np.where(recent,295,296))
    return a[prev.notna() & e.kind.reindex(a.index).eq(280)]


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,news(p,revisions(events()),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'пересмотр плана, идея после full и 2019')
