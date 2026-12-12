"""К42–44: рекомендации, приближённые будние даты, прошлые цены."""
from functools import lru_cache
import numpy as np
import pandas as pd
from . import puti
from .krug37 import inputs
from .krug36_38_extended import source

RULES={39:('S','L','H'),40:('U','T','W'),41:('C05','C10','C15')}
PRICE=puti.UP/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
EVENT=puti.REPO/'docs/plany/gibrid/krug_19/REKOMENDACII_AB.csv'


@lru_cache(None)
def events():
    cols=['stupen','v_rasshirennom','ticker','rek_publ','rek_izvestna_s','rek_dps','rek_reestr','ishod_izvesten_s']
    p=pd.read_csv(EVENT,usecols=cols)
    p=p.loc[p.stupen.eq('vtoroj')&p.v_rasshirennom.eq('да')].copy()
    p=p.rename(columns={'rek_publ':'published','rek_izvestna_s':'known','rek_dps':'dps','rek_reestr':'record','ishod_izvesten_s':'stop'})
    p['stop']=p.stop.replace('не подтверждён','2200-01-01')
    for col in ('published','known','record','stop'):p[col]=pd.to_datetime(p[col],errors='raise')
    if (p.published>p.known).any() or (p.dps<0).any():raise ValueError('Некорректный факт рекомендации')
    p['E1']=[pd.offsets.BDay().rollback(d) for d in p.record]
    p['E2']=p.E1-pd.offsets.BDay(1)
    return p


@lru_cache(None)
def prices():
    p=pd.read_parquet(PRICE,columns=['ticker','date','close'],filters=[('date','<=',pd.Timestamp('2026-02-03'))])
    if p.date.max()>pd.Timestamp('2026-02-03') or p.duplicated(['ticker','date']).any():raise ValueError('Цена: дата или дубликат')
    if not (p.close.gt(0)&np.isfinite(p.close)).all():raise ValueError('Некорректная цена')
    return p


def attach_prices(rows,price):
    left=rows[['ticker','date']].assign(row_id=np.arange(len(rows))).sort_values('date')
    right=price.rename(columns={'date':'price_date'}).sort_values('price_date')
    out=pd.merge_asof(left,right,left_on='date',right_on='price_date',by='ticker',allow_exact_matches=False)
    return out.sort_values('row_id').reset_index(drop=True)


def forecast(rows,h,n,event=None,price=None):
    event=events() if event is None else event
    price=prices() if price is None else price
    p=rows.reset_index(drop=True).copy()
    matched=attach_prices(p,price)
    p['price']=matched.close
    p['price_date']=matched.price_date
    q=p.date+pd.offsets.BDay(h)
    base=(p.A+p.B)/2 if n!=41 else (p.f_harj+p.B)/2
    additions={rule:np.zeros(len(p)) for rule in RULES[n]}
    for ev in event.itertuples():
        active=p.ticker.eq(ev.ticker)&p.date.ge(ev.known)&p.date.lt(ev.stop)
        if not active.any():continue
        if p.loc[active,'price'].isna().any():raise ValueError('Нет прошлой цены для рекомендации')
        expected=pd.Series(np.where(p.date.lt('2023-07-31'),ev.E2,ev.E1),index=p.index)
        y=np.where(active,ev.dps/p.price.to_numpy(),0.)
        if ((y[active]<0)|(y[active]>=1)).any():raise ValueError('Дивдоходность вне[0,1)')
        simple=y*y
        if n==39:
            hit=active&q.eq(expected)
            for rule,value in [('S',simple),('L',np.log1p(-y)**2),('H',.5*simple)]:additions[rule][hit]+=value[hit]
        elif n==40:
            for rule,kernel in [('U',[(-1,1/3),(0,1/3),(1,1/3)]),('T',[(-1,.25),(0,.5),(1,.25)]),('W',[(j,.2) for j in range(-2,3)])]:
                for offset,weight in kernel:
                    hit=active&q.eq(expected+pd.offsets.BDay(offset))
                    additions[rule][hit]+=weight*simple[hit]
        else:
            hit=active&q.eq(expected)
            for rule,c in [('C05',.5),('C10',1),('C15',1.5)]:additions[rule][hit]+=c*simple[hit]
    p['baseline']=base
    p['projected_date']=q
    for rule in RULES[n]:
        p[f'add_{rule}']=additions[rule]
        p[f'H{n}_{rule}']=base+additions[rule]
    return p


def prepare(period,h):
    return source(37,h) if period=='extended' else inputs(period,h)


def prove_future(rows,h,n,cutoff):
    event=events().copy();price=prices().copy()
    original=forecast(rows,h,n,event,price)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    event.loc[event.known.gt(cutoff),'dps']*=2
    price.loc[price.date.ge(cutoff),'close']*=3
    altered=forecast(other,h,n,event,price)
    cols=[f'H{n}_{r}' for r in RULES[n]]
    mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
