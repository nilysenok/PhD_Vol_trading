"""Independent R10B observed-slot labels, no source paths and no target fields."""
from collections import Counter
from fractions import Fraction
import numpy as np
import pandas as pd
from intervals import log_ratio_bounds
NS=10**9;GRID_START=10*3600*NS;GRID_END=(18*3600+20*60)*NS
LATE=np.array([(18*3600+m*60)*NS for m in [0,10,20]],np.int64)


class UnresolvedEnergy(Exception):pass


def energy_sign(opening,closing,late,work_sequence=(128,256,512)):
    """Returns strict late-majority bit. Exact cancellation precedes intervals."""
    opening=np.asarray(opening);closing=np.asarray(closing);late=np.asarray(late,bool)
    assert opening.dtype==closing.dtype==np.dtype(float)
    if not ((opening>0)&(closing>0)&np.isfinite(opening)&np.isfinite(closing)).all():raise ValueError('Invalid observed prices')
    signed=Counter();representatives={};nonzero=False
    for a,b,islate in zip(opening,closing,late):
        ratio=Fraction.from_float(float(b))/Fraction.from_float(float(a))
        if ratio==1:continue
        nonzero=True
        canonical=max(ratio,1/ratio);key=(canonical.numerator,canonical.denominator)
        signed[key]+=1 if islate else -1;representatives[key]=(a,b)
    if not nonzero:return dict(z=0,zero=True,work=0,lower=0,upper=0,power=0,cancelled=True)
    keys=[key for key,w in signed.items() if w]
    if not keys:return dict(z=0,zero=False,work=0,lower=0,upper=0,power=0,cancelled=True)
    a=np.array([representatives[key][0] for key in keys],float);b=np.array([representatives[key][1] for key in keys],float)
    weights=[signed[key] for key in keys]
    for work in work_sequence:
        l,h=log_ratio_bounds(b,a,work=work);slo=[];shi=[]
        for left,right in zip(l,h):
            left,right=int(left),int(right)
            if left>=0:lo,hi=left*left,right*right
            elif right<=0:lo,hi=right*right,left*left
            else:lo,hi=0,max(left*left,right*right)
            slo.append(lo);shi.append(hi)
        lower=sum(w*(lo if w>0 else hi) for w,lo,hi in zip(weights,slo,shi))
        upper=sum(w*(hi if w>0 else lo) for w,lo,hi in zip(weights,slo,shi))
        if lower>0 or upper<=0:return dict(z=int(lower>0),zero=False,work=work,lower=lower,upper=upper,power=2*work,cancelled=False)
    raise UnresolvedEnergy('Exact sign unresolved; must not replace by M=1 or epsilon')


def observed_days(bars):
    assert list(bars.columns)==['timestamp','open','close']
    stamp=pd.to_datetime(bars.timestamp);assert stamp.dt.tz is None and not stamp.isna().any()
    assert stamp.is_unique and stamp.is_monotonic_increasing
    day=stamp.dt.normalize();slot=(stamp-day).to_numpy().astype('timedelta64[ns]').astype(np.int64)
    keep=(slot>=GRID_START)&(slot<=GRID_END)&((slot-GRID_START)%(10*60*NS)==0)
    b=bars.loc[keep].copy();b['day']=day[keep].to_numpy();b['slot']=slot[keep]
    result={}
    for d,g in b.groupby('day',sort=True):
        o=g.open.to_numpy(float);c=g.close.to_numpy(float)
        if not ((o>0)&(c>0)&np.isfinite(o)&np.isfinite(c)).all():
            result[d]=dict(M=1,Z=0,reason='invalid',work=0);continue
        if not np.isin(g.slot.to_numpy(),LATE).any():
            result[d]=dict(M=1,Z=0,reason='no_late',work=0);continue
        sign=energy_sign(o,c,np.isin(g.slot.to_numpy(),LATE))
        result[d]=dict(M=int(sign['zero']),Z=0 if sign['zero'] else sign['z'],reason='zero' if sign['zero'] else 'ok',**{k:v for k,v in sign.items() if k not in ['zero','z']})
    return result


def from_queries(query,axis,days):
    """Only ticker/date inputs: target RV/tp are forbidden at the interface."""
    assert list(query.columns)==['ticker','date'] and list(axis.columns)==['ticker','date']
    assert not query.duplicated(['ticker','date']).any() and not axis.duplicated(['ticker','date']).any()
    rows=[]
    for t,q in query.groupby('ticker',sort=False):
        a=pd.DatetimeIndex(axis.loc[axis.ticker.eq(t),'date']).sort_values()
        for date in q.date:
            date=pd.Timestamp(date);pos=a.searchsorted(date,side='left')-1
            if pos<0:d=pd.NaT;value=dict(M=1,Z=0,reason='unknown',work=0)
            else:
                d=a[pos];assert d<date
                value=days[t].get(d,dict(M=1,Z=0,reason='no_day',work=0))
            rows.append(dict(ticker=t,date=date,d=d,quarter=date.quarter,**value))
    return pd.DataFrame(rows).sort_values(['ticker','date']).reset_index(drop=True)
