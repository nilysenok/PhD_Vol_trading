"""К66–68: фиксированная вселенная, явная публикация и календарные гипотезы."""
import numpy as np
import pandas as pd
from .krug39_41_core import EVENT,PRICE,prices,attach_prices
from .krug45_47_core import prepare
from .krug51_calendar import calendar
from .krug63_facts import events,collect
from .krug63_calendar import dates,delay_weights

RULES={63:('GROSS','NET','LOG'),64:('BUS','RHYTHM','HOLIDAY'),65:('N20','N63','N252')}


def forecast(rows,h,n,event=None,price=None,observed=None):
    p=rows.reset_index(drop=True).copy();period=p.period_tag.iloc[0]
    event=events() if event is None else event;price=prices() if price is None else price
    observed=calendar(period) if observed is None else observed
    matched=attach_prices(p,price);p['price']=matched.close;p['price_date']=matched.price_date
    base=.25*p.f_harj.to_numpy()+.75*p.B.to_numpy()
    p['baseline']=base
    from .krug42_44_core import forecast as old_forecast
    p['baseline_reference']=old_forecast(p,h,44,price=price).H44_W75
    additions={rule:np.zeros(len(p)) for rule in RULES[n]}
    distributions={rule:delay_weights(p.date,int(rule[1:]),observed) for rule in RULES[n]} if n==65 else {}
    for ev in event.itertuples():
        active=p.ticker.eq(ev.ticker)&p.date.ge(ev.known)
        if ev.status!='утверждена':active &= p.date.lt(ev.stop)
        if not active.any():continue
        if p.loc[active,'price'].isna().any():raise ValueError('Нет прошлой цены')
        y=np.where(active,ev.dps/p.price.to_numpy(),0.)
        if ((y[active]<0)|(y[active]>=1)).any():raise ValueError('Дивдоходность вне шкалы')
        approved=p.date.ge(ev.agm_known) if pd.notna(ev.agm_known) else np.zeros(len(p),bool)
        for rule in RULES[n]:
            mode=rule if n==64 else 'BUS';q,e=dates(p,h,ev.record,mode,observed)
            simple=y*y
            if n==63:
                final=simple if rule=='GROSS' else ((.87*y)**2 if rule=='NET' else np.log1p(-y)**2)
                term=np.where(approved,final,.5*simple)
            else:term=simple*np.where(approved,1.,.5)
            if n==65:
                mass=distributions[rule]
                for offset in range(8):
                    hit=active&q.eq(e+pd.Timedelta(days=offset))
                    additions[rule][hit]+=(term*mass[:,offset])[hit]
            else:
                hit=active&q.eq(e);additions[rule][hit]+=term[hit]
    p['projected_date']=p.date+pd.offsets.BDay(h)
    for rule in RULES[n]:
        p[f'add_{rule}']=additions[rule];p[f'H{n}_{rule}']=base+additions[rule]
        p[f'H{n}_{rule}_k']=base+pd.Series(additions[rule],index=p.index).groupby(p.ticker).shift(250).fillna(0).to_numpy()
    return p


def prove_future(rows,h,n,cutoff):
    event=events();price=prices().copy();observed=calendar(rows.period_tag.iloc[0])
    original=forecast(rows,h,n,event,price,observed)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    event.loc[event.known.gt(cutoff),'dps']*=2
    event.loc[event.agm_known.gt(cutoff),'agm_known']=pd.Timestamp('2200-01-01')
    event.loc[event.stop.gt(cutoff),'status']='otkloneno'
    price.loc[price.date.ge(cutoff),'close']*=3
    altered=forecast(other,h,n,event,price,frozenset(d for d in observed if d<cutoff))
    cols=[f'H{n}_{r}{k}' for r in RULES[n] for k in ('','_k')];mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
