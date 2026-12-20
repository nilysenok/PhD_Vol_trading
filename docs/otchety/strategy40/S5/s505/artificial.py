"""Public, hand-constructed panel. Assign schedules before sorting calendar dates."""
from dataclasses import replace
from fractions import Fraction as Q
import pandas as pd
from conditional.schedule05 import Bar,address
from capital05_panel import panel
from r05_adapter import PAPERS,BARS,PRICES,require


def cases():
    seed=panel()
    reserved=set(seed.original_raw.vremya.dt.date)|set(seed.index_bars.index.date)
    schedules=[]
    for base,n in ((2015,4),(2019,3)):
        for t in (5,10):
            for cycle in (0,1):
                for i in range(17):
                    y=base+(i+cycle)%n
                    d=next(x for x in pd.bdate_range(f'{y}-02-01',f'{y}-11-30').date
                           if x not in reserved and x.weekday() in (1,3))
                    reserved.add(d)
                    schedules.append((d,t,i,cycle))
    require(len(schedules)==136,'matrix calendar')
    return sorted(schedules)


def window(d,p,t,case,move=0):
    """Four D x J cells and three changes of the second threshold per state."""
    require(0<=case<17 and t in range(5,11),'synthetic case')
    state,mode=divmod(case,7)
    w=100.9375 if mode in (0,1) else 100.75
    v,z={4:(100.9375,100.875),5:(99.5,99.875),6:(100.375,100.125)}.get(
        mode,(100.625,100.875))
    for k in [*range(1,t+15),45]:
        j=k-t
        c,h,lo=99,100,98
        if state<2 and j>=0:
            if j==0:
                c,h,lo=100.25,w,100
            elif 1<=j<=7:
                c,h,lo=100,100.375,99.5
                if j==1 and state:
                    c=100.125
                if j==4:
                    lo=98.75
                    c=98.75 if mode in (1,3) else 99
            elif j<=10:
                c,h,lo=99,v,98.5
            elif j==11:
                c,h,lo=z,101,99
            else:
                c=h=lo=100+move if k==45 else 100
        yield Bar(p,address(d,k),Q(c),Q(h),Q(lo),Q(c),Q(1))


def grid():
    for d,t,i,cycle in cases():
        for j,p in enumerate(PAPERS):
            mode=(j+i)%17
            move=Q((mode%7)-3+cycle,8)
            yield d,p,t,mode,list(window(d,p,t,mode,move))


def matrix():
    selected=panel()
    records=[]
    index={}
    for d,p,t,mode,bars in grid():
        for b in bars:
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
