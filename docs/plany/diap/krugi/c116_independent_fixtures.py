"""Compact generated native crosses with three acceleration populations."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def raw(ticker,cash=False):
    plan={d:0 for d in pd.bdate_range('2014-10-01',periods=25)}
    for year in range(2015,2022):
        dates=pd.bdate_range(f'{year}-01-05',periods=9)
        plan.update({d:(i//3+1 if i%3==1 else 0) for i,d in enumerate(dates)})
        plan[pd.Timestamp(f'{year}-12-30')]=0
    rows=[]
    for day,pattern in sorted(plan.items()):
        for minute in (600,610,620,630,640,650,660,670,1100,1120,1140):
            c=150. if pattern and not cash and minute>=660 else 100.
            v=200. if pattern==3 and ticker=='AFLT' and minute<=660 else 100.
            if pattern and minute==660:
                v=1000. if pattern==1 and ticker=='AFLT' else 200. if pattern==3 and ticker=='AFLT' else 500.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=c,high=c+1.,low=c-1.,close=c,
                volume=v,div=.0001 if minute==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
