"""Generated loss memories, unequal joint REF losses and broad/narrow recoveries."""
import pandas as pd
from c112_independent_fixtures import markets as rate_frames,TICKERS
from c107_book import prepare_market_boundary


def plan():
    out={d:-1 for d in pd.bdate_range('2014-10-01',periods=25)}
    for y in range(2015,2022):
        out.update({d:i for i,d in enumerate(pd.bdate_range(f'{y}-01-05',periods=8))})
        out[pd.Timestamp(f'{y}-12-30')]=-1
    return out


def raw(ticker,cash=False):
    rows=[];j=TICKERS.index(ticker)
    for day,kind in sorted(plan().items()):
        active=kind>=0 and kind%2==0 and not cash;wide=kind%4!=2
        for m in (600,610,630,660,670,680,690,1050,1060,1070,1100,1120,1130,1140):
            c=100.+j*.3;v=1000. if m in (600,610,630) else 20.
            if active:
                c={660:130.,670:70. if wide or j==0 else 140.,680:75. if j==0 else 85. if wide else 145.,690:135.,1050:140.,1060:160. if kind%4==2 else 140.,1070:145.,1100:150.,1120:150.,1130:150.,1140:150.}.get(m,100.+j*.3)
                v=3000. if m==660 else 4000. if m==670 else 6000. if m in (690,1060) else 1000. if m in (600,610,630,680) else 20.
            rows.append(dict(vremya=day+pd.Timedelta(minutes=m),open=c,high=c+1.,low=c-1.,close=c,volume=v,div=.0001 if m==610 else 0.,zapret_div=False))
    return pd.DataFrame(rows)


def markets(cash=False):
    full,standard,original,sources=rate_frames();outputs=[];basket={t:raw(t,cash) for t in TICKERS}
    for template in (full,standard,original):
        market={k:v for k,v in template.items() if k not in ('setka','dni')}
        market['bary']={t:b.copy(deep=True) for t,b in basket.items()};outputs.append(prepare_market_boundary(market))
    joined=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True);sources=dict(sources)
    sources.update(original_raw=joined.copy(),normalized_raw=joined.copy());return (*outputs,sources)
