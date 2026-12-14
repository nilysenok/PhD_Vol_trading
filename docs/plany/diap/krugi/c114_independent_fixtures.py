"""Compact generated levels/peer cycles: each mechanism has its own target day."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def raw(ticker,cash=False):
    plan={d:0 for d in pd.bdate_range('2014-10-01',periods=25)}
    for year in range(2015,2022):
        dates=pd.bdate_range(f'{year}-01-05',periods=7)
        plan.update({d:(i//2+1 if i%2 else 0) for i,d in enumerate(dates)})
        plan[pd.Timestamp(f'{year}-12-30')]=0
    rows=[]
    for day,mechanism in sorted(plan.items()):
        if cash or not mechanism:prices=(100.,100.,100.)
        elif ticker=='AFLT':prices=(100.,150.,200.) if mechanism!=2 else (150.,100.,200.)
        elif mechanism==1:prices=(150.,100.,150.)
        elif mechanism==2:prices=(100.,150.,200.)
        else:prices=(100.,150.,100.)
        for minute in (600,610,620,630,640,650,660,670,680,690):
            price=prices[0] if minute<630 else prices[1] if minute<660 else prices[2]
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=price,
                high=price+1.,low=price-1.,close=price,volume=100.,div=.0001 if minute==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[]
    basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
