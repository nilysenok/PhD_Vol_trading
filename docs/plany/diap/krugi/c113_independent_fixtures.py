"""Finite generated raw with native crosses and profitable isolated overnight BG."""
import numpy as np
import pandas as pd
from c112_independent_fixtures import TICKERS,markets as rate_frames
from c107_book import prepare_market_boundary


def raw(cash=False):
    dates=list(pd.bdate_range('2014-01-01',periods=90))
    for year in range(2015,2022):
        first=pd.bdate_range(f'{year}-01-05',periods=2)
        dates.extend(first);dates.append(pd.Timestamp(f'{year}-12-30'))
    rows=[];last=100.
    for day in sorted(set(dates)):
        base=last*(1.002 if not cash else 1.)
        for minute in range(600,1081,10):
            previous=last
            price=100. if cash else base if minute<660 else base*1.6*1.002**((minute-660)//10)
            opening=price/1.002 if minute>=660 and not cash else price
            rows.append(dict(vremya=day+pd.Timedelta(minutes=minute),open=opening,
                high=max(opening,price)*1.001,low=min(opening,price)*.999,close=price,
                volume=100. if minute==660 and not cash else 20.,
                div=.0001 if minute==610 and not cash else 0.,zapret_div=False))
            last=price
    return pd.DataFrame(rows)


def markets(cash=False):
    templates=rate_frames();outputs=[];basket={t:raw(cash).assign(
        open=lambda b:b.open*(1+i*.01),high=lambda b:b.high*(1+i*.01),
        low=lambda b:b.low*(1+i*.01),close=lambda b:b.close*(1+i*.01)) for i,t in enumerate(TICKERS)}
    for market in templates[:3]:
        value={k:v for k,v in market.items() if k not in ('setka','dni')}
        value['bary']={t:b.copy(deep=True) for t,b in basket.items()}
        outputs.append(prepare_market_boundary(value))
    sources=dict(templates[3]);allraw=pd.concat([b.assign(ticker=t) for t,b in basket.items()],ignore_index=True)
    sources.update(original_raw=allraw.copy(),normalized_raw=allraw.copy())
    return (*outputs,sources)
