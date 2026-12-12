"""К45–47: статус только после публикации, прошлые вероятности."""
from functools import lru_cache
import numpy as np
import pandas as pd
from .krug39_41_core import EVENT,PRICE,events as original_events,prices,attach_prices,prepare

RULES={42:('S','L','H'),43:('G','T','F'),44:('W50','W67','W75')}


@lru_cache(None)
def events():
    p=original_events().copy()
    status=pd.read_csv(EVENT,usecols=['ishod'])
    p['status']=status.loc[p.index,'ishod']
    allowed=['утверждена','otkloneno','pereneseno','utverzhdeno_inache']
    if not p.status.isin(allowed).all():raise ValueError('Неизвестный исход рекомендации')
    return p


def probability(rows,event,ticker=None):
    history=event if ticker is None else event.loc[event.ticker.eq(ticker)]
    history=history.assign(success=history.status.eq('утверждена').astype(int))
    grouped=history.groupby('stop').success.agg(['sum','count']).sort_index()
    end=grouped.index.searchsorted(rows.date,side='right')
    prefix=np.vstack([np.zeros(2),grouped[['sum','count']].to_numpy().cumsum(axis=0)])
    s,n=prefix[end].T
    return (s+1)/(n+2)


def forecast(rows,h,n,event=None,price=None,projected_date=None):
    event=events() if event is None else event
    price=prices() if price is None else price
    p=rows.reset_index(drop=True).copy()
    matched=attach_prices(p,price)
    p['price']=matched.close;p['price_date']=matched.price_date
    q=p.date+pd.offsets.BDay(h) if projected_date is None else projected_date
    common=probability(p,event) if n==43 else None
    ticker_prob={t:probability(p,event,t) for t in p.ticker.unique()} if n==43 else {}
    additions={rule:np.zeros(len(p)) for rule in RULES[n]}
    for ev in event.itertuples():
        active=p.ticker.eq(ev.ticker)&p.date.ge(ev.known)
        if not active.any():continue
        if p.loc[active,'price'].isna().any():raise ValueError('Нет прошлой цены для рекомендации')
        expected=pd.Series(np.where(p.date.lt('2023-07-31'),ev.E2,ev.E1),index=p.index)
        hit=active&q.eq(expected)
        y=np.where(active,ev.dps/p.price.to_numpy(),0.)
        if ((y[active]<0)|(y[active]>=1)).any():raise ValueError('Дивдоходность вне[0,1)')
        known=p.date.ge(ev.stop).to_numpy()
        success=float(ev.status=='утверждена')
        for rule in RULES[n]:
            if n==42:
                weight=known*success
                term=np.log1p(-y)**2 if rule=='L' else y*y*(.5 if rule=='H' else 1)
            elif n==43:
                prior={'G':common,'T':ticker_prob[ev.ticker],'F':np.ones(len(p))}[rule]
                weight=np.where(known,success,prior)
                term=y*y
            else:
                weight=np.where(known,success,1.)
                term=y*y
            additions[rule][hit]+=(term*weight)[hit]
    p['baseline']=(p.A+p.B)/2 if n!=44 else (p.f_harj+p.B)/2
    p['projected_date']=q
    for rule in RULES[n]:
        base=p.baseline
        if n==44:
            w={'W50':.5,'W67':2/3,'W75':.75}[rule]
            base=(1-w)*p.f_harj+w*p.B
        p[f'add_{rule}']=additions[rule]
        p[f'H{n}_{rule}']=base+additions[rule]
    return p


def prove_future(rows,h,n,cutoff):
    event=events().copy();price=prices().copy()
    original=forecast(rows,h,n,event,price)
    other=rows.copy();other.loc[other.tp.ge(cutoff),'rv']*=17
    other.loc[other.date.gt(cutoff),['A','B','f_harj']]*=7
    event.loc[event.known.gt(cutoff),'dps']*=2
    event.loc[event.stop.gt(cutoff),'status']='otkloneno'
    price.loc[price.date.ge(cutoff),'close']*=3
    altered=forecast(other,h,n,event,price)
    cols=[f'H{n}_{r}' for r in RULES[n]]
    mask=original.date.le(cutoff)
    np.testing.assert_array_equal(original.loc[mask,cols],altered.loc[mask,cols])
