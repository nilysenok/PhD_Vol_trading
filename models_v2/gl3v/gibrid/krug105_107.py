"""Перенос премии RVI между расчётными сессиями у перерыва."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug81_83 import FIXED
from .krug102_104 import schedule,load_facts,pooled,previous,closes,project

SPAN = (1,2,5)


def weights(q,n):
    years = range(q.dt.year.min()-1,q.dt.year.max()+2)
    closed = np.array([f'{y}-{m:02d}-{d:02d}' for y in years for m,d in FIXED],dtype='datetime64[D]')
    dates = q.to_numpy(dtype='datetime64[D]')
    dates,rev = np.unique(dates,return_inverse=True)
    offsets = {k:np.busday_offset(dates,k,holidays=closed) for k in range(-6,6)}
    hit = {k:np.busday_count(offsets[k-1],offsets[k])>1 for k in range(-5,6)}
    for length in SPAN:
        if n==107:
            parts = [hit[k]*(1-abs(k)/(length+1)) for k in range(-length,length+1)]
        else:
            parts = [hit[-k if n==105 else k]*2.**(-k) for k in range(length+1)]
        yield f'L{length}',np.maximum.reduce(parts)[rev]


def calculate(base,period,h,n):
    p = pooled(period,h)
    pd.testing.assert_frame_equal(base,p[base.columns],check_exact=True)
    cal = schedule(p[['ticker','date']],h,'PUBLIC',load_facts())
    active = p.date.dt.weekday.lt(5)&~cal.special
    q = project(p.date,h).Q
    bank = [previous(closes(period),p.date,i)[1] for i in (102,103,104)]
    b = pd.concat(bank,axis=1).mean(axis=1)
    result = {}
    for rule,v in weights(q,n):
        w = np.where(active,v,0.)
        m = b.pow(w)
        result[rule] = p.assign(Q=q,B=b,w=w,M=m,**{f'H{n}_{rule}':m*p.P})
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(105,106,107))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,[f'L{k}' for k in SPAN],calculate,'перенос премии RVI, идея после full и 2019')
