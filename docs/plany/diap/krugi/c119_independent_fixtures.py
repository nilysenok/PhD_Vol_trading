"""Generated recovery bars, rank rotation, and two complete excursions before close."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def raw(ticker,cash=False):
    plan={d:False for d in pd.bdate_range('2014-10-01',periods=25)}
    for year in range(2015,2022):
        dates=pd.bdate_range(f'{year}-01-05',periods=3)
        plan.update({d:i==1 for i,d in enumerate(dates)});plan[pd.Timestamp(f'{year}-12-30')]=False
    rows=[]
    for day,signal in sorted(plan.items()):
        active=signal and not cash
        minutes=range(600,1141,10) if signal else (600,610,630,650,770,1060,1070,1100,1120,1140)
        for minute in minutes:
            c=100.
            if active:
                c={660:150.,670:80.,680:100.,690:130.,700:90.,710:130.}.get(minute,130. if minute>710 else 100.)
                if minute==770:c=90. if ticker=='AFLT' else 130.
                if minute>=1060:c=180. if ticker=='AFLT' else 150.
            o=120. if active and minute in (720,730,740,750) else c
            v=1000. if active and minute in (670,680,690) else 100.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=o,high=max(o,c)+1.,low=min(o,c)-1.,close=c,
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
