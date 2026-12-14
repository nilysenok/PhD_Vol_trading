"""Generated credit add, partial renewal, and collective reduce/restore/reset paths."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def raw(cash=False):
    plan={d:0 for d in pd.bdate_range('2014-10-01',periods=25)}
    for year in range(2015,2022):
        dates=pd.bdate_range(f'{year}-01-05',periods=3)
        plan.update({d:i for i,d in enumerate(dates)});plan[pd.Timestamp(f'{year}-12-30')]=0
    rows=[]
    for day,pattern in sorted(plan.items()):
        live=not cash;minutes=range(600,1141,10) if pattern else (600,610,630,650,770,1060,1070,1100,1120,1140)
        for minute in minutes:
            c=o=100.;v=100.
            if live and pattern==1:
                c={660:200.,670:90.,680:100.}.get(minute,230. if minute>=690 else 100.);o=c
                if minute==660:o=100.;v=2000.
                elif minute==670:o=112.;v=3000.
            elif live and pattern==2 and minute<=630:c=o=250. if day.year%2 else 90.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=o,high=max(o,c)+1.,low=min(o,c)-1.,close=c,
                volume=v,div=.0001 if minute==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
