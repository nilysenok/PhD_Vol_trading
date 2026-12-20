"""One shared synthetic panel for all three independently switchable conditions."""
from dataclasses import replace
from fractions import Fraction as Q
from itertools import product
import pandas as pd
from conditional.schedule05 import Bar,address
from capital05_panel import panel
from r05_adapter import PAPERS,BARS,PRICES,require


COMBOS=tuple(product((2,Q(5,2),3),(96,98,100),(1,2)))
TARGETS=PAPERS[:5]


def window(d,t,x,y,z,shift=0):
    """Only addresses through the closed bar t. O always equals the previous C."""
    require(t in (16,32),'window')
    for i,p in enumerate(PAPERS):
        if i<5:
            initial=1100+shift
            closes=[initial,initial+x]+[initial]*6+[initial+5-x]+[initial+1]*6+[initial+9]
        else:
            sign=-1 if i<11 else 1
            pivot=100+sign*Q(z)
            closes=[100]*7+[pivot]*7+[pivot*Q(64+sign,64)]*2
        previous=Q(closes[0])
        for j,c in enumerate(closes,1):
            v=Q(c)
            high,low=max(previous,v),min(previous,v)
            if i<5:
                if j==2:
                    high,low=initial+4,initial-4
                elif j==9:
                    high,low=initial+8,initial-100+y
                elif j==15:
                    high=initial+1+(y-96)
            yield Bar(p,address(d,t-16+j),previous,Q(high),Q(low),v,Q(1))
            previous=v


def cases():
    seed=panel()
    reserved=set(seed.original_raw.vremya.dt.date)|set(seed.index_bars.index.date)
    for year in (2015,2019):
        used=0
        for d in pd.bdate_range(str(year)+'-02-01',str(year+2)+'-12-20').date:
            if d in reserved or d.weekday() not in (1,3):
                continue
            cycle,n=divmod(used,21)
            yield d,16*(1+cycle%2),n
            used+=1
            if used==210:
                break
        require(used==210,'synthetic dates')


def matrix():
    selected=panel()
    records=[]
    index={}
    for d,t,n in cases():
        shift=1100 if n>=18 else 0
        for b in window(d,t,*COMBOS[n%18],shift):
            records.append([b.ticker,b.time,*map(float,(b.open,b.high,b.low,b.close,b.volume))])
            index[b.time]=100.
        for i,p in enumerate(PAPERS):
            buy=1110+shift if i<5 else 100
            sale=buy+(4 if n%3 else -2) if i<5 else buy
            for k,price in ((t+2,buy),(45,sale)):
                stamp=address(d,k)
                records.append([p,stamp,*([float(price)]*4),1.])
                index[stamp]=100.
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
