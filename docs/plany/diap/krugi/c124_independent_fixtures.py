"""Generated isolated rebound, fixed-cohort rotation and observed pre-night weakness."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def plan():
    out={d:0 for d in pd.bdate_range('2014-10-01',periods=25)}
    for y in range(2015,2022):
        for kind,month in enumerate((1,4,7),1):
            dates=pd.bdate_range(f'{y}-{month:02}-01',periods=3)
            out.update({d:kind if i==1 else 0 for i,d in enumerate(dates)})
    return out


def raw(ticker,cash=False):
    rows=[]
    for day,kind in sorted(plan().items()):
        if cash:kind=0
        for m in (range(600,1150,10) if kind else (600,610,630,650,660,690,800,1000,1040,1060,1070,1100,1120,1140)):
            c=100.;v=1000.
            if kind==1:
                c=200. if ticker=='AFLT' and m<660 else 50. if ticker=='AFLT' and m==660 else 135. if ticker=='AFLT' and m==670 else 150. if ticker=='AFLT' and m==680 else 200. if m>=890 else 100.
                v=4000. if ticker=='AFLT' and m==660 else 7000. if m==890 else 1000.
            elif kind==2:
                c=(150. if m>=890 else 100.) if ticker in ('AFLT','ALRS') else (112. if ticker=='MGNT' else 110.) if m>=1060 else 100.
                if ticker in ('AFLT','ALRS') and m>=1060:c=160.
                v=7000. if ticker in ('AFLT','ALRS') and m==890 else 20. if ticker not in ('AFLT','ALRS') and m>=1060 else 1000.
            elif kind==3:
                c=200. if m>=890 else 100.
                if m>=1110:c=180. if ticker=='AFLT' else 205.
                v=7000. if m==890 else 1000.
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
