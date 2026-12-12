"""Дисперсия прошлых цен, с учётом уже известных единиц."""
import numpy as np
import pandas as pd
from . import puti
from .obem import TICKERS

CORP=puti.REPO/'data/corporate_actions.csv'


def normalize(price):
    p=price.sort_values(['ticker','date']).reset_index(drop=True).copy()
    corp=pd.read_csv(CORP,parse_dates=['date'])
    applied=corp.loc[corp.status.eq('applied')&corp.factor.notna()]
    if applied.date.ge('2017-01-01').any():raise ValueError('Нужна отдельная asof-нормировка нового события')
    for ev in applied.itertuples():
        if ev.factor<=0:raise ValueError('Некорректный корпоративный множитель')
        p.loc[p.ticker.eq(ev.ticker)&p.date.lt(ev.date),'close']*=ev.factor
    # provider_adjusted events, including VTBR, are deliberately not applied twice.
    return p


def history(price,window,kind):
    p=normalize(price)
    r=np.log(p.close/p.groupby('ticker').close.shift())
    squared=np.minimum(r,0)**2 if kind==55 else r*r
    sums=squared.groupby(p.ticker).transform(lambda s:s.rolling(window,min_periods=window).sum())
    if kind==55:floor=2*sums/window
    else:
        largest=squared.groupby(p.ticker).transform(lambda s:s.rolling(window,min_periods=window).max())
        floor=(sums-largest)/(window-1)
    if floor.min() < -1e-12:raise ValueError('Отрицательная оценка дисперсии')
    return p[['ticker','date']].assign(risk_floor=np.maximum(floor,0))


def asof(rows,hist):
    left=rows[['ticker','date']].assign(row_id=np.arange(len(rows))).sort_values('date')
    right=hist.rename(columns={'date':'risk_date'}).sort_values('risk_date')
    return pd.merge_asof(left,right,left_on='date',right_on='risk_date',by='ticker',allow_exact_matches=False).sort_values('row_id').reset_index(drop=True)


def floor_for_rows(rows,price,window,kind):
    hist=history(price,window,kind)
    if kind==56:return asof(rows,hist)
    # The market universe is fixed, never inferred from future target eligibility.
    grid=pd.MultiIndex.from_product([TICKERS,pd.Index(rows.date.unique()).sort_values()],names=['ticker','date']).to_frame(index=False)
    available=asof(grid,hist)
    market=available.groupby('date').agg(risk_floor=('risk_floor','median'),risk_count=('risk_floor','count'),risk_date=('risk_date','max'))
    market['risk_floor']=market.risk_floor.where(market.risk_count>=12)
    out=rows[['date']].merge(market,on='date',how='left',validate='many_to_one')
    return out


def corporate_manifest():
    import hashlib
    table=pd.read_csv(CORP,usecols=['ticker','date','factor','status'])
    table=table.loc[table.status.isin(['applied','provider_adjusted'])].sort_values(['ticker','date']).reset_index(drop=True)
    digest=hashlib.sha256(table.to_csv(index=False).encode()).hexdigest()
    return table.assign(source=str(CORP),sha256_normalized=digest)
