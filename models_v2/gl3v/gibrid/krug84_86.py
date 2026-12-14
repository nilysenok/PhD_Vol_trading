"""Специальные торги и перерывы, К87–89."""
import argparse

import numpy as np
import pandas as pd

from .calendar72 import schedule,load_facts
from .g005_outputs import run
from .krug72_74 import multiplier
from .krug81_83 import ENDS,market,project,source


def composite(levels,u,n):
    z = np.exp(levels[['d1','d5','d22']])
    combined = dict(A=z.mean(axis=1),G=np.exp(np.log(z).mean(axis=1)),R=np.sqrt(z.pow(2).mean(axis=1)))
    out = {}
    for rule,v in combined.items():
        shock = u*(v-1).clip(lower=0)
        if n==84:
            shock *= v
        if n==86:
            shock *= z.max(axis=1)/z.min(axis=1)
        out[rule] = shock
    return out


def calculate(base,period,h,n):
    cal = schedule(base[['ticker','date']],h,'PUBLIC',load_facts())
    m,num = multiplier(base,cal,'PUBLIC')
    gaps = project(base.date,h).rename(columns={'Q':'Q_fixed'})
    risk = market(source(ENDS[period]),base.date,upper=n==85)
    levels = risk.reindex(base.date).reset_index(drop=True)
    u = gaps.U.where(base.date.dt.weekday<5,0)
    out = {}
    for rule,x in composite(levels,u,n).items():
        p = pd.concat([base,cal,gaps],axis=1)
        p['X'] = x.where(~cal.special,0.)
        p['M'],p['used'] = m,num.astype(int)
        delta = np.where(cal.special,m-1,p.X)
        p[f'H{n}_{rule}'] = p.baseline_reference+delta*p.baseline
        out[rule] = p
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=(84,85,86))
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,'AGR',calculate,'сочетание календарей, идея после full и 2019')
