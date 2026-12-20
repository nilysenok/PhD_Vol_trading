"""A balanced set of exact-decimal toy paths on synthetic session dates only."""
from dataclasses import replace
from fractions import Fraction as Q
import pandas as pd
from conditional.schedule05 import Bar,address
from capital05_panel import panel
from r05_adapter import PAPERS,BARS,PRICES,require


def pattern(i):
    require(0<=i<20,'configuration')
    if i>=16:
        return ('ZZZZZ','LLZLL','DDHHM','MHMHH')[i-16],False
    a,b,c=i&1,i&2,i&4
    left=('' if a else 'M')+('H' if b else '')+('D' if c else '')
    right=('M' if a else '')+('' if b else 'H')+('' if c else 'D')
    return left+'L'+right+'Z',i<8


def artificial(d,t,p,word,hit,exit_price='102.50',end='102.2'):
    value=dict(D='97',L='99',Z='100',M='101',H='102.1')
    closes=['100']*3+[value[c] for c in word]+['101',end]+[end]*4+[exit_price]
    for j,c in enumerate(closes,1):
        price=Q(c)
        high=Q(102) if j<=3 else Q('102.1' if hit else '102.2') if j==9 else price
        low=Q(98) if j<=3 else price
        yield Bar(p,address(d,t-10+j),price,high,low,price,Q(1))


def cases():
    seed=panel()
    reserved=set(seed.original_raw.vremya.dt.date)|set(seed.index_bars.index.date)
    for year in (2015,2019):
        used=0
        for d in pd.date_range(str(year)+'-02-01',periods=145,freq='W-TUE').date:
            if d in reserved:
                continue
            t=10+10*(used//20)
            yield d,t,used%20
            used+=1
            if used==80:
                break
        require(used==80,'synthetic dates')


def matrix():
    selected=panel()
    records=[]
    index={}
    for d,t,n in cases():
        for i,p in enumerate(PAPERS):
            word,hit=pattern((n+i)%20)
            sale='101.5' if n%3==0 else '102.5'
            for b in artificial(d,t,p,word,hit,sale):
                records.append([p,b.time,*map(float,(b.open,b.high,b.low,b.close,b.volume))])
                index[b.time]=100.
    generated=pd.DataFrame(records,columns=BARS)
    irao=generated.ticker=='IRAO'
    generated.loc[irao,PRICES]=generated.loc[irao,PRICES].map(lambda v:float(Q(str(v))*100))
    generated.loc[irao,'volume']/=100
    raw=pd.concat([selected.original_raw,generated],ignore_index=True)
    raw=raw.sort_values(['ticker','vremya']).reset_index(drop=True)
    ix=pd.Series(index,name='close',dtype='float64').rename_axis('begin')
    joined=pd.concat([selected.index_bars,ix]).sort_index()
    return replace(selected,original_raw=raw,index_bars=joined,
                   index_days=joined.groupby(joined.index.normalize()).last().rename_axis('den'))
