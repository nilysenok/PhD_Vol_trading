"""Доступность версий календаря на начало московского дня."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .krug39_41_core import PRICE
from .select66 import ROOT

DIR = ROOT/'calendar_g005'
START = pd.Timestamp('2025-03-01')
LIMIT = pd.Timestamp('2026-02-28')
FIRST_QUERY = pd.Timestamp('2025-01-01')
DAYS = pd.date_range(FIRST_QUERY,'2026-04-30')


def read(name):
    df = pd.read_csv(DIR/f'{name}.csv',keep_default_na=False)
    if df.empty:
        raise ValueError(f'Нет опубликованного источника {name}')
    ts = pd.to_datetime(df.published_at_msk,format='mixed',utc=True)
    df['pub'] = ts.dt.tz_convert('Europe/Moscow').dt.tz_localize(None)
    return df.sort_values('pub',kind='stable')


@lru_cache(None)
def load_facts():
    rules, overrides, owners = [read(k) for k in ('WEEKEND_RULES','DAY_OVERRIDES','TICKER_STARTS')]
    if len(owners)!=17 or owners.ticker.duplicated().any():
        raise ValueError('Ожидалось 17 бумаг')
    sources = pd.read_csv(DIR/'SOURCES.csv')
    for d in (rules,overrides,owners):
        used = d.loc[d.pub.notna()]
        if not used.source_id.isin(sources.source_id).all():
            raise ValueError('Не указан источник')
    for d in (rules,overrides):
        if not d.session_type.isin(['weekend','main']).all() or not d.session_open.isin([0,1]).all():
            raise ValueError('Неизвестный режим')
        if d.pub.isna().any():
            raise ValueError('Отсутствует время объявления')
    v = pd.read_parquet(PRICE,columns=['ticker','date','volume'],
                        filters=[('date','>=',START),('date','<=',pd.Timestamp('2026-02-03'))])
    volumes = v[v.date.dt.weekday.ge(5)&v.volume.gt(0)][['ticker','date']]
    return rules,overrides,owners,volumes


def market(regs,overrides,days):
    state = {'main':np.asarray(days.weekday<5),'weekend':np.zeros(len(days),bool)}
    for r in regs.itertuples():
        weekdays = [int(c) for c in r.weekdays.split('|')]
        ix = (days>=pd.Timestamp(r.effective_from))&(days<=pd.Timestamp(r.effective_to))
        ix &= days.weekday.isin(weekdays)&(days>=START)&(days<=LIMIT)
        state[r.session_type][ix] = bool(r.session_open)
    for r in overrides.itertuples():
        d = pd.Timestamp(r.date)
        if START<=d<=LIMIT and d in days:
            state[r.session_type][days.get_loc(d)] = bool(r.session_open)
    return state['main'],state['weekend']


def schedule(keys,h,mode,facts):
    """Каждый запрос получает только объявления до t и прошлые признаки объёма."""
    if mode not in ('ALL','PUBLIC','KNOWN'):
        raise ValueError(mode)
    rules,overrides,owners,volumes = facts
    p = keys[['ticker','date']].reset_index(drop=True)
    default = p.date+pd.offsets.BDay(h)
    result = pd.DataFrame(dict(Q=default,special=False,first=False))
    versions = {}
    starts = {r.ticker:(r.pub,pd.Timestamp(r.start_date)) for r in owners.itertuples()
              if pd.notna(r.pub) and r.start_date}
    first_trade = volumes.groupby('ticker').date.min().to_dict()
    for t,ix in p.loc[p.date.ge(FIRST_QUERY)].groupby('date').groups.items():
        valid_r = rules.loc[rules.pub.lt(t)]
        valid_d = overrides.loc[overrides.pub.lt(t)]
        version = (len(valid_r),len(valid_d))
        if version not in versions:
            versions[version] = market(valid_r,valid_d,DAYS)
        main,weekend = versions[version]
        origin = DAYS.get_loc(t)
        cache = {}
        for i in ix:
            ticker = p.at[i,'ticker']
            pub,dt = starts.get(ticker,(pd.Timestamp.max,pd.Timestamp.max))
            admission = dt if pub<t else pd.Timestamp.max
            if mode=='ALL' or (mode=='KNOWN' and first_trade.get(ticker,pd.Timestamp.max)<t):
                admission = START
            if admission not in cache:
                special = weekend & (DAYS>=admission)
                open_days = np.flatnonzero((main|special)[origin+1:])
                if len(open_days)<h:
                    raise ValueError('Недостаточная длина проекции')
                j = origin+1+open_days[h-1]
                cache[admission] = DAYS[j],bool(special[j]),bool(special[j] and not special[j-1])
            q,w,first = cache[admission]
            result.at[i,'Q'] = q
            result.at[i,'special'] = w
            result.at[i,'first'] = first
    return result
