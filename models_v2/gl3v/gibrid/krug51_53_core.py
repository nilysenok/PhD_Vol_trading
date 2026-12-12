"""К54–56: предсказанный календарь и причинная коррекция риска."""
import numpy as np
import pandas as pd
from .krug39_41_core import EVENT,PRICE,prices
from .krug42_44_core import events,forecast as status_forecast
from .krug45_47_core import prepare
from .krug51_calendar import calendar,project,scale

RULES={51:('N1','N2','N4'),52:('MON','FRI','BOTH'),53:('N1','N2','N4')}


def forecast(rows,h,n,observed=None,event=None,price=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    observed=calendar(period) if observed is None else observed
    known=status_forecast(p,h,44,event,price)
    base=.25*p.f_harj.to_numpy()+.75*p.B.to_numpy()
    p['baseline']=base;p['baseline_reference']=known.H44_W75
    p['price']=known.price;p['price_date']=known.price_date
    p['projected_date']=known.projected_date
    for rule in RULES[n]:
        count=2 if n==52 else int(rule[1:])
        q,all_days=project(p.date,h,count,observed)
        weekday=q.dt.dayofweek
        multiplier=np.ones(len(p))
        if n==51:
            cell=weekday.astype(float).where(weekday.ge(5))
            multiplier=scale(p,base,cell)
        elif n==52:
            allowed={'MON':[0],'FRI':[4],'BOTH':[0,4]}[rule]
            cell=weekday.astype(float).where(all_days&weekday.isin(allowed))
            multiplier=scale(p,base,cell)
        term=known.add_W75.to_numpy()
        if n==53:
            term=status_forecast(p,h,44,event,price,projected_date=q).add_W75.to_numpy()
        p[f'add_{rule}']=term
        p[f'calendar_Q_{rule}']=q
        p[f'calendar_all_{rule}']=all_days
        p[f'multiplier_{rule}']=multiplier
        p[f'H{n}_{rule}']=base*multiplier+term
    return p


def prove_future(rows,h,n,cutoff):
    event=events().copy();price=prices().copy();observed=calendar(rows.period_tag.iloc[0])
    original=forecast(rows,h,n,observed,event,price)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    event.loc[event.known.gt(cutoff),'dps']*=2
    event.loc[event.stop.gt(cutoff),'status']='otkloneno'
    price.loc[price.date.ge(cutoff),'close']*=3
    changed=frozenset(d for d in observed if d<cutoff)
    altered=forecast(other,h,n,changed,event,price)
    cols=[f'H{n}_{r}' for r in RULES[n]];mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
