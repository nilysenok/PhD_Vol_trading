"""Independent draft43 formula oracles; no production imports or I/O."""
from datetime import timedelta
import math


def positive(value):
    value=float(value)
    if not math.isfinite(value) or value<=0:raise ValueError('bad present price')
    return value


def old_net_cash(raw_gross_dps,unit_multiple,after_tax=.87):
    """Expected old cash contract ONCE; never call on already-normalized cash."""
    if not all(math.isfinite(x) and x>=0 for x in (raw_gross_dps,unit_multiple,after_tax)):
        raise ValueError('bad cash contract values')
    return raw_gross_dps*unit_multiple*after_tax


def tr_intervals(calendar,tickers,quotes,net_cash):
    if len(tickers)!=17 or len(set(tickers))!=17:raise ValueError('fixed17 universe required')
    if any(b<=a for a,b in zip(calendar,calendar[1:])):raise ValueError('ordered unique calendar')
    result=[None]*len(calendar)
    for i in range(1,len(calendar)):
        first,last=calendar[i-1:i+1];returns=[]
        for ticker in tickers:
            if (first,ticker) not in quotes or (last,ticker) not in quotes:break
            previous,current=positive(quotes[first,ticker]),positive(quotes[last,ticker])
            cash=float(net_cash.get((last,ticker),0.))
            if not math.isfinite(cash) or cash<0:raise ValueError('bad normalized cash')
            returns.append((current+cash)/previous-1)
        if len(returns)==17:result[i]=sum(returns)/17
    return result


def calendar_interest(rate,first_close,last_close):
    """Only prior effective observations; never future backfill."""
    capital=1.;day=first_close+timedelta(days=1)
    while day<=last_close:
        known=[d for d in rate if d<=day]
        if not known:return None
        value=float(rate[max(known)])
        if not math.isfinite(value) or 1+value/365<=0:raise ValueError('bad effective rate')
        capital*=1+value/365;day+=timedelta(days=1)
    return capital


def excess(calendar,returns,rate,index,window):
    if index<window:return None
    values=returns[index-window+1:index+1]
    if len(values)!=window or any(x is None for x in values):return None
    first,last=calendar[index-window],calendar[index]
    benchmark=calendar_interest(rate,first,last)
    if benchmark is None:return None
    gross=math.prod(1+x for x in values)
    return gross/benchmark-1


def overlap_values(highs,lows,window):
    if len(highs)!=len(lows):raise ValueError('same daily ranges required')
    values=[None]*len(highs)
    for i in range(1,len(highs)):
        a,b=float(highs[i-1]),float(highs[i]);c,d=float(lows[i-1]),float(lows[i])
        if not all(math.isfinite(x) for x in (a,b,c,d)) or min(a-c,b-d)<0:raise ValueError('bad daily range')
        enclosing=max(a,b)-min(c,d);intersection=max(0.,min(a,b)-max(c,d))
        values[i]=intersection/enclosing if enclosing else 1.
    out=[None]*len(values)
    for i in range(window,len(values)):out[i]=sum(values[i-window+1:i+1])/window
    return out


def maximum_age(closes,window):
    c=[positive(x) for x in closes];out=[None]*len(c)
    for i in range(window-1,len(c)):
        maximum=max(c[i-window+1:i+1])
        latest=max(j for j in range(i-window+1,i+1) if c[j]==maximum)
        out[i]=i-latest
    return out
