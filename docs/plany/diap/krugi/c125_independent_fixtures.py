"""Generated two-date decline/reclaim, filled positive gap and negative group breadth."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def plan():
    out={d:('base',0) for d in pd.bdate_range('2014-10-01',periods=25)}
    for y in range(2015,2022):
        for kind,month in enumerate((1,4,7),1):
            for i,d in enumerate(pd.bdate_range(f'{y}-{month:02}-01',periods=4)):
                out[d]=('p' if i==1 else 'd' if i==2 else 'base',kind)
    return out


def raw(ticker,cash=False):
    rows=[]
    for day,(phase,kind) in sorted(plan().items()):
        if cash:phase='base'
        minutes=range(600,1150,10) if phase!='base' else (600,610,620,630,660,700,800,1000,1060,1100,1120,1140)
        for m in minutes:
            c=100.;v=1000.;low=None
            if phase=='p' and m>=1060:c=10. if kind==1 else 200.
            if phase=='d' and kind==1:
                c=8. if m==600 else 200. if m>=1060 else 100.;v=100. if m<640 else 1000.
                if m==600:
                    c=20. if ticker=='ALRS' else c;low=11. if ticker=='ALRS' else 5.
            elif phase=='d' and kind==2:c=190. if m==610 and ticker!='ALRS' else 240. if m>=1060 else 220.
            elif phase=='d' and kind==3:c=500. if m>=1060 else 220. if day.year==2017 else 100.;v=2000. if m in (600,610,620) else 1000.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=m),open=c,high=c+1.,low=c-1. if low is None else low,close=c,
                volume=v,div=.0001 if m==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
