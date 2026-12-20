"""Only a synthetic S5-02 market. No source path, loaded observations or results."""
from dataclasses import replace
from fractions import Fraction as Q
import pandas as pd

from capital05_panel import panel
from conditional.schedule05 import Bar,address,prior
from r05_adapter import PAPERS,BARS,PRICES,require


def artificial(day,mode):
    """Five potential buyers. Twelve peer stocks supply breadth without crossing their own high."""
    assert mode in ('A','B','C','ALL','JUMP','OUT')
    rows=[]
    for j in range(1,14):
        for i,p in enumerate(PAPERS):
            value=Q(100)
            if i<5 and j>=4:
                value=Q('101.2') if j<13 else Q(102 if mode=='ALL' else 100)
            if i>=5 and (j==3 and mode in ('C','ALL') or j==4 and mode!='OUT'):
                value=Q(99)
            rows.append(Bar(p,address(day,j),value,max(value,Q(101)),value,value,Q(1)))
    low={'B':'99','ALL':'99','JUMP':'100.1','OUT':'99'}.get(mode,'98')
    values=[Q(100),Q(100),Q('101.1') if mode!='OUT' else Q(100),
            Q('101.18') if mode in ('A','ALL') else Q('101.22')]
    return rows,{day:dict(enumerate(values,1)),prior(day):{1:Q(low),54:Q(101)}}


def matrix():
    selected=panel()
    base=selected.original_raw
    reserved=set(base.vremya.dt.date)|set(selected.index_bars.index.date)
    stocks=[]
    index={}
    for year in (2015,2019):
        used=0
        for day in pd.date_range(str(year)+'-02-01',periods=145,freq='W-TUE').date:
            if day in reserved or prior(day) in reserved:
                continue
            mode=('A','B','C','ALL','JUMP','OUT')[used%6]
            rows,m=artificial(day,mode)
            for b in rows:
                stocks.append([b.ticker,b.time,*map(float,(b.open,b.high,b.low,b.close,b.volume))])
            for d,values in m.items():
                for j,v in values.items():
                    index[address(d,j)]=float(v)
            used+=1
            if used==120:
                break
        require(used==120,'synthetic calendar')
    data=pd.DataFrame(stocks,columns=BARS)
    irao=data.ticker=='IRAO'
    data.loc[irao,PRICES]*=100
    data.loc[irao,'volume']/=100
    raw=pd.concat([base,data],ignore_index=True).sort_values(['ticker','vremya']).reset_index(drop=True)
    ix=pd.Series(index,name='close',dtype='float64').rename_axis('begin')
    joined=pd.concat([selected.index_bars,ix]).sort_index()
    return replace(selected,original_raw=raw,index_bars=joined,
                   index_days=joined.groupby(joined.index.normalize()).last().rename_axis('den'))
