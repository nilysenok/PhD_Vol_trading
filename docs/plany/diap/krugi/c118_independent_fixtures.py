"""Compact native-volume source, early under-level turnover, positive evening reclaim."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def raw(cash=False):
    plan={d:False for d in pd.bdate_range('2014-10-01',periods=25)}
    for year in range(2015,2022):
        dates=pd.bdate_range(f'{year}-01-05',periods=3)
        plan.update({d:i==1 for i,d in enumerate(dates)});plan[pd.Timestamp(f'{year}-12-30')]=False
    rows=[]
    for day,signal in sorted(plan.items()):
        active=signal and not cash
        for minute in (600,610,630,660,670,680,690,1060,1070,1100,1120,1140):
            c=({660:130.,670:90.,680:140.,690:135.,1060:150.,1070:150.,1100:150.,1120:150.,1140:150.}.get(minute,100.) if active else 100.)
            v=3000. if active and minute==660 else 1000. if active and minute==670 else 6000. if active and minute in (680,690,1060) else 1000. if minute in (600,610,630) else 20.
            o=c
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=o,high=max(o,c)+1.,low=min(o,c)-1.,
                close=c,volume=v,div=.0001 if minute==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
