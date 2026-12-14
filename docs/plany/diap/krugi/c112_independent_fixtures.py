"""Finite generated OHLCV only. No market/raw/support readers and no fits."""
import numpy as np
import pandas as pd

TICKERS = ('AFLT', 'ALRS', 'HYDR', 'IRAO', 'LKOH', 'LSRG', 'MGNT', 'MOEX',
           'MTLR', 'MTSS', 'NVTK', 'OGKB', 'PHOR', 'RTKM', 'SBER', 'TATN', 'VTBR')


def raw_one(cash=False, scale=1.):
    rows = []
    def add(date, minute, o=100., h=101., l=99., c=100., v=20.):
        rows.append(dict(vremya=pd.Timestamp(date)+pd.Timedelta(minutes=minute),
            open=o*scale, high=h*scale, low=l*scale, close=c*scale,
            volume=v, div=0., zapret_div=False))
    for date in pd.bdate_range('2014-10-01', periods=25):
        for minute in (600, 610, 630, 660, 670, 680, 690, 700):
            add(date, minute)
    for year in range(2015, 2022):
        date = pd.bdate_range(f'{year}-01-05', periods=1)[0]
        for minute in (600, 610, 630):
            add(date, minute)
        if cash:
            for minute in (660, 670, 680, 690, 700):
                add(date, minute)
        else:
            add(date, 660, 102., 105., 99., 104., 500.)
            add(date, 670, 104., 106., 104., 105., 20.)
            add(date, 680, 100., 101., 98., 99., 20.)
            add(date, 690, 103., 106., 102., 105., 20.)
            add(date, 700, 105., 107., 104., 106., 20.)
        following = date+pd.offsets.BDay(1)
        for minute in (540, 600, 610, 630, 640):
            add(following, minute)
        for minute in (600, 610, 630, 660):
            add(pd.Timestamp(f'{year}-12-30'), minute)
    return pd.DataFrame(rows).sort_values('vremya', kind='stable').reset_index(drop=True)


def raw_basket(cash=False, sparse=False):
    return {ticker: raw_one(cash=cash or (sparse and i > 0), scale=1.+i*.01)
            for i, ticker in enumerate(TICKERS)}


def markets(cash=False, sparse=False):
    from c105_independent_synthetic import rate_markets
    from c110_independent_fixtures import nominal
    from c107_book import prepare_market_boundary
    full, standard, original, sources = rate_markets(nominal())
    dates = pd.date_range('2014-01-01', '2021-12-30')
    for label in ('base', 'adjusted'):
        steps = sources[f'rate_{label}_nominal']
        sources[f'rate_{label}_calendar'] = steps.reindex(steps.index.union(dates)).ffill().reindex(dates)
    basket, outputs = raw_basket(cash, sparse), []
    for label, template in (('adjusted', full), ('adjusted', standard), ('base', original)):
        copy = dict(template, bary={t: b.copy() for t, b in basket.items()},
            bumagi=list(TICKERS), stavka=sources[f'rate_{label}_calendar'].copy())
        copy.pop('setka', None)
        copy.pop('dni', None)
        copy['c105_rate_evidence'] = {k: sources[k].copy() for k in (
            'rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')}
        outputs.append(prepare_market_boundary(copy))
    allraw = pd.concat([b.assign(ticker=t) for t, b in basket.items()], ignore_index=True)
    sources['original_raw'], sources['normalized_raw'] = allraw.copy(), allraw.copy()
    return (*outputs, sources)
