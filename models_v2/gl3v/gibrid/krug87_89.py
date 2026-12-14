"""Раздельные календари прогнозов и расчётов по бумагам."""
import argparse

import numpy as np
import pandas as pd

from .g005_outputs import run
from .krug39_41_core import prices, attach_prices
from .krug63_facts import events
from .krug66_68 import DATA
from .krug81_83 import FIXED

RULES = {87:('FF','FB','PF'),88:('SOON','LATE','RAMP'),89:('CAP','ROOT','CROSS')}


def anchor(record,fixed):
    days = np.array([f'{y}-{m:02d}-{d:02d}' for y in range(record.year-1,record.year+1)
                     for m,d in FIXED if fixed],dtype='datetime64[D]')
    dates = np.busday_offset(record.date(),[-1,0],roll='backward',holidays=days)
    return tuple(pd.Timestamp(v) for v in dates)


def risk(base,period,h):
    total = np.zeros(len(base))
    result = base.copy()
    for i in (84,85,86):
        for k in 'AGR':
            name = f'H{i}_{k}'
            path = DATA/f'krug_{i}/{name}_{period}_h{h}.parquet'
            p = pd.read_parquet(path,columns=['ticker','date','Q','Q_fixed','special','M','X'])
            pd.testing.assert_frame_equal(p[['ticker','date']],base[['ticker','date']])
            total += np.where(p.special,p.M,1+p.X)
            if name=='H84_A':
                result[['Q','Q_fixed']] = p[['Q','Q_fixed']]
            else:
                pd.testing.assert_frame_equal(result[['Q','Q_fixed']],p[['Q','Q_fixed']])
    result['V'] = result.baseline*(total/9)
    result['PF'] = result.Q.where(result.date.ge('2025-03-01'),result.Q_fixed)
    return result


def amount(rule,y,v,d,approved):
    prob = dict(SOON=1/(1+d/30),LATE=1-.5/(1+d/30),RAMP=np.maximum(0.,1-d/90)).get(rule,.5)
    jump = y*y
    if rule=='CAP':
        jump = np.maximum(0.,jump-v)
    if rule=='ROOT':
        jump = np.hypot(v,jump)-v
    if rule=='CROSS':
        jump += 2*y*np.sqrt(v/np.pi)
    return np.where(approved,1.,prob)*jump


def dividends(p,n,ev):
    out = {k:np.zeros(len(p)) for k in RULES[n]}
    for e in ev.itertuples():
        mask = p.ticker.eq(e.ticker)&p.date.ge(e.known)&p.date.le(e.record)
        if e.status!='утверждена':
            mask &= p.date.lt(e.stop)
        s = p.loc[mask]
        if s.empty:
            continue
        for rule in RULES[n]:
            early,late = anchor(e.record,rule!='FB')
            due = pd.Series(early,index=s.index).where(s.date.lt('2023-07-31'),late)
            q = s.Q_fixed if rule in ('FF','FB') else s.PF
            hit = s.loc[q.eq(due)]
            y = e.dps/hit.price.to_numpy()
            if not ((y>=0)&(y<1)).all():
                raise ValueError('Недопустимая доходность')
            d = (e.record-hit.date).dt.days.to_numpy()
            ok = hit.date.ge(e.agm_known).to_numpy() if pd.notna(e.agm_known) else False
            out[rule][hit.index] += amount(rule,y,hit.V.to_numpy(),d,ok)
    return out


def calculate(base,period,h,n):
    p = risk(base,period,h)
    quotes = attach_prices(p,prices())
    p['price'],p['price_date'] = quotes.close,quotes.price_date
    out = {}
    for rule,addition in dividends(p,n,events()).items():
        out[rule] = p.assign(D=addition,**{f'H{n}_{rule}':p.V+addition})
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n',type=int,choices=RULES)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    run(args.n,args.check,RULES[args.n],calculate,'два календаря, идея после full и 2019')
