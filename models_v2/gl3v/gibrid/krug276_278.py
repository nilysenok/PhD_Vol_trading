"""Длительность плана, его новизна и связь с уведомлением о дивиденде."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug273_275 import plans,projected,source,regress,run,K,ENDS,warmup as load_plans
from .disclosure_state import audit,source as dividends,active


def measures(e,cash):
    p = e.reset_index(drop=True).copy()
    p['fresh'] = np.exp2(-(p.date-p.known).dt.days/7)
    p['wait'] = ((p.plan-p.known).dt.days/30).clip(upper=1)
    events = p[['ticker','date','plan']].reset_index().merge(
        cash[['ticker','date','record']],on=['ticker','date'])
    delay = (events.record-events.plan).dt.days
    p['linked'] = p.index.isin(events.loc[delay.between(0,31),'index']).astype(float)
    return p


@lru_cache(None)
def table(period):
    end = ENDS[period]
    e = plans()
    e = e[e.date<=pd.Timestamp(end)]
    return measures(e,active(dividends(end),e.date))


def warmup():
    load_plans()
    audit()
    for period in ENDS:
        table(period)


def exposure(p,e,n):
    col = {276:'fresh',277:'wait',278:'linked'}[n]
    days = e.plan.to_numpy(dtype='datetime64[D]')
    keys = ['ticker','date','PF']
    idx = pd.MultiIndex.from_frame(p[keys])
    def at(k):
        due = np.busday_offset(days,k,roll='forward')
        return e.assign(PF=pd.to_datetime(due)).groupby(keys)[col].max().reindex(idx,fill_value=0.)
    return np.column_stack([at(k) for k in (-1,0,1)])


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    return regress(p,exposure(projected(period,h),table(period),n),n)


def execute(n,check):
    run(n,check,[f'P{k}' for k in K],calculate,'стадия собрания, идея после full и 2019')
