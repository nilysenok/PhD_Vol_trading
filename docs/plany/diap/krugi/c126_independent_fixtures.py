"""Generated base sources plus neutral-day extras after one intermediate observed date."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def plan():
    out={d:('r',0) for d in pd.bdate_range('2014-10-01',periods=25)}
    for y in range(2015,2022):
        for kind,month in enumerate((1,4,7),1):
            for phase,d in zip(('r','p','u','d'),pd.bdate_range(f'{y}-{month:02}-01',periods=4)):out[d]=(phase,kind)
    return out


def raw(ticker,cash=False):
    rows=[]
    for day,(phase,kind) in sorted(plan().items()):
        if cash:kind=0
        for m in (range(600,1140,10) if phase=='p' and kind else (600,610,630,1050,1060,1070,1100,1120,1130)):
            c=100.;v=1000.
            if kind==1:
                c=(400. if m>=660 else 100.) if phase=='p' else (110. if ticker=='ALRS' else 402.) if phase=='u' else (111. if ticker=='ALRS' else 403.) if phase=='d' else 100.
                if phase=='p' and m>=1060:c=420.
            elif kind==2:
                c=(10. if m>=660 else 300.) if phase=='p' else (11. if ticker=='ALRS' else 8.) if phase=='u' else (14. if ticker=='ALRS' else 11.) if phase=='d' else 100.
                if phase=='p' and m>=1060:c=5.
            elif kind==3:
                if ticker in ('AFLT','ALRS'):
                    c=(400. if m>=660 else 100.) if phase=='p' else (400. if day.year==2017 and ticker=='ALRS' else 410.) if phase=='u' else 411. if phase=='d' else 100.
                else:c=99. if phase=='u' else 100.
            if phase=='p' and kind and (kind!=3 or ticker in ('AFLT','ALRS')):v=7000. if m==660 else 2000. if m<660 else 1000.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=m),open=c,high=c+1.,low=c-1.,close=c,volume=v,
                div=.0001 if m==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    sources=dict(sources);joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
