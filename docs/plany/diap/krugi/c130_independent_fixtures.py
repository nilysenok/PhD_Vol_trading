"""Generated pivot rotation, signed-volume and majority-discount families."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def plan():
    out={d:-1 for d in pd.bdate_range('2014-10-01',periods=25)}
    for y in range(2015,2022):
        out.update({d:i for i,d in enumerate(pd.bdate_range(f'{y}-01-05',periods=6))});out[pd.Timestamp(f'{y}-12-30')]=-1
    return out


def raw(ticker,cash=False):
    rows=[]
    for day,phase in sorted(plan().items()):
        for m in (600,630,660,760,770,780,1050,1060,1070,1100,1120,1130):
            o=c=100.;v=30.
            if not cash and phase in (0,1):
                if m==600:o,c,v=95.,85.,400.
                elif m==660:o,c,v=110.,130. if phase==0 else 150.,100. if phase==0 else 200.
                elif m in (760,770,780):o=c=115.;v=10.
                elif m in (1050,1060,1070):o=c=100. if phase==0 else 120.;v=20.
                elif m==1100:o=c=120.
            elif not cash and phase in (3,4):
                if m==600:o=c=110.;v=800.
                elif m==660:o=c=50.;v=200.
                elif m in (760,770,780):o=c=80. if ticker=='AFLT' else 100.;v=10.
                elif m in (1050,1060,1070):o=c=120.;v=20.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=m),open=o,high=max(o,c)+1.,low=min(o,c)-1.,close=c,volume=v,div=.0001 if m==630 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')};market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True);sources=dict(sources);sources.update(original_raw=joined.copy(),normalized_raw=joined.copy())
    return (*outputs,sources)
