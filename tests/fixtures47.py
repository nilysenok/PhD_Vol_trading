"""Generated own OHLC/cash only. No production imports, loaders or real rows."""
from types import SimpleNamespace
import math
import numpy as np
import pandas as pd
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']


def close_from_losses(losses,initial=100.):
    out=[float(initial)]
    for loss in losses:out.append(out[-1]*math.exp(-float(loss)))
    return np.asarray(out)


def bars(close,days=None,high=None,low=None,opening=None,calendar=None):
    c=np.asarray(close,float);n=len(c)
    day=(pd.bdate_range('2017-01-02',periods=n).values.astype('datetime64[D]') if days is None
         else np.asarray(days,dtype='datetime64[D]'))
    own=np.unique(day);calendar=own if calendar is None else np.asarray(calendar,dtype='datetime64[D]')
    return SimpleNamespace(c=c,o=c.copy() if opening is None else np.asarray(opening,float),
        h=c*1.01 if high is None else np.asarray(high,float),
        l=c*.99 if low is None else np.asarray(low,float),day=day,days=own,
        didx=np.searchsorted(own,day),cal=np.searchsorted(calendar,own),
        fown=np.ones(n,np.int8),fmkt=np.ones(n,np.int8),v=np.ones(n),
        rc=None,ro=None,div=None,cm=None,xc=None)


def market(daily,h4=None,h1=None):
    per={'D':daily,'H4':h4 if h4 is not None else daily,'H1':h1 if h1 is not None else daily}
    cal={tf:np.unique(np.concatenate([b.days for b in values.values()])) for tf,values in per.items()}
    last=pd.Timestamp(cal['D'][-1]);idx=pd.bdate_range('2013-01-01',last)
    rate=pd.Series(0.,index=pd.date_range('2013-01-01',last))
    return SimpleNamespace(bars=per,cal=cal,rate=rate,ev=None,mode='razrabotka',last=last,
        ref={'idx':(idx.values.astype('datetime64[D]'),100*np.exp(.001*np.arange(len(idx)))),
             'own':{t:(b.days,b.c) for t,b in daily.items()}})


def market17(n=220):
    daily={t:bars((100+j)*np.exp(.001*np.arange(n))) for j,t in enumerate(TICKERS)}
    return market(daily)


def range_market(shift=1,width=3,n=140):
    low=100+(np.arange(n)%2)*shift;high=low+width;close=np.full(n,102.)
    db=bars(close,high=high,low=low)
    return market({'AFLT':db}),db


def point_states(mk):
    return {t:(np.ones(len(b.c),bool),np.ones(len(b.c))) for t,b in mk.bars['H4'].items()}


def copy_arrays(mk):
    return {tf+'/'+t+'/'+k:np.asarray(v).copy() for tf,per in mk.bars.items()
            for t,b in per.items() for k,v in vars(b).items() if isinstance(v,np.ndarray)}


def close_from_returns(returns,initial=100.):
    out=[float(initial)]
    for r in returns:out.append(out[-1]*math.exp(float(r)))
    return np.asarray(out)


def gap_body_prices(pairs,initial=100.):
    c=[float(initial)];o=[float(initial)]
    for gap,body in pairs:
        o.append(c[-1]*math.exp(float(gap)));c.append(o[-1]*math.exp(float(body)))
    return np.asarray(o),np.asarray(c)


def repeated_session_fixture():
    day=np.array(['2017-01-02']*3+['2017-01-03']*2+['2017-01-06']*2+['2017-01-09'],dtype='datetime64[D]')
    local=np.arange(len(day))-np.searchsorted(day,day)
    keys=day.astype(int)*64+local
    previous=[int(np.datetime64('2016-12-30').astype(int))*64+1]*3+[int(keys[2])]*2+[int(keys[4])]*2+[int(keys[6])]
    return keys,day,previous
