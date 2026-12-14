"""K560. Calendar displacements from completed pairs, prices from common endpoints."""
import calendar
from functools import lru_cache
import numpy as np
import pandas as pd
from . import krug549_551 as mem, flow530
from .krug513_515 import BREAK, KEY, HS, ROOT

BASE = ['log_last','log_market','log_T','end_share','drift','abs_drift','has_drift','duration',
        'dom','length','sin_month','cos_month']
TIME = ['expected_gap',*[f'origin_{i}' for i in range(1,7)],*[f'weekday_{i}' for i in range(1,7)]]
SIGNAL = ['q','q0','z','z0','p','p0','f0']
FIELDS = BASE+[f'{col}_{h}' for h in HS for col in TIME+SIGNAL]
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]


@lru_cache(None)
def boundary(y,m):
    end = pd.Timestamp(y,m,calendar.monthrange(y,m)[1])
    return end-pd.Timedelta(days=max(end.weekday()-4,0))


@lru_cache(None)
def calendar_features(keys,h):
    dates = pd.DatetimeIndex(keys)
    if not dates.is_unique or not dates.is_monotonic_increasing or not dates.normalize().equals(dates):
        raise ValueError('calendar')
    day = dates.to_numpy(dtype='datetime64[D]').astype(int)
    weekday = dates.weekday.to_numpy()
    # Positive h counts weekdays strictly after t, even when t falls on a weekend.
    b = pd.DatetimeIndex(np.busday_offset(dates.to_numpy(dtype='datetime64[D]'),h,roll='backward'))
    hits = np.array([t==boundary(t.year,t.month) for t in dates])
    rows = []
    counts = [{} for _ in range(8)]
    gaps = np.zeros(8)
    totals = np.zeros(8)
    n_hits = 0
    for j,t in enumerate(dates):
        # The latest eligible endpoint is j-1, never j.
        start = j-1-h
        if start>=0:
            delta = day[j-1]-day[start]
            for w in [7,weekday[start]]:
                counts[w][delta] = counts[w].get(delta,0)+1
                gaps[w] += day[j-1]-day[j-2]
                totals[w] += 1
            n_hits += hits[j-1]
        w = weekday[j]
        current = boundary(t.year,t.month)
        target = boundary(b[j].year,b[j].month)
        q = int(b[j]==target)
        z = int((target-b[j]).days==7)
        same = int(current==target)
        if totals[7]:
            def avg(u,v):
                return (u+v/totals[7])/(totals[w]+1)
            p0 = p = 0.
            for offset,n in counts[7].items():
                future = t+pd.Timedelta(days=int(offset))
                if future==boundary(future.year,future.month):
                    mass = avg(counts[w].get(offset,0),n)
                    p += mass
                    if future==current:
                        p0 += mass
            gap = avg(gaps[w],gaps[7])
            freq = n_hits/totals[7]
        else:
            p0 = p = gap = freq = np.nan
        rows.append([gap,*[float(w==i) for i in range(1,7)],
                     *[float(b[j].weekday()==i) for i in range(1,7)],q,q*same,z,z*same,p,p0,freq])
    return pd.DataFrame(rows,index=dates,columns=TIME+SIGNAL,dtype=float)


def daily(bars):
    t = bars.timestamp
    minutes = t.dt.hour*60+t.dt.minute
    use = minutes.between(600,1100)
    if not (t.is_monotonic_increasing and t.is_unique and
            (minutes[use]%10==0).all() and (t[use].dt.second==0).all()):
        raise ValueError('clock')
    a = bars.loc[use]
    if not (np.isfinite(a.open+a.close+a.volume)&a.open.gt(0)&a.close.gt(0)&a.volume.ge(0)).all():
        raise ValueError('prices')
    close = minutes[use]>=1080
    vol = a.close*a.volume
    r = np.log(a.close/a.open)
    frame = pd.DataFrame(dict(price=a.close,T=vol,energy=r*r,late=vol.where(close,0.),
                              e_late=(r*r).where(close,0.),rc=r.where(close,0.),count=close.astype(int)))
    daily = frame.groupby(t[use].dt.normalize()).agg({c:'last' if c=='price' else 'sum' for c in frame})
    ok = daily['count'].gt(0)
    return daily.assign(uc=daily.late/daily['T'].where(ok&daily['T'].gt(0)),
                        ec=daily.e_late/daily.energy.where(ok&daily.energy.gt(0)),
                        rc=daily.rc.where(ok))[['price','T','uc','ec','rc']]


def displacement(dates,prices):
    # This intersection is made on historical price rows, never on future forecast keys.
    prices = prices.dropna().sort_index()
    if len(prices.columns)!=17 or not prices.index.is_unique:
        raise ValueError('price endpoints')
    out = pd.DataFrame(0.,index=dates,columns=[*prices.columns,'has_drift','duration'])
    first = dates.to_period('M').to_timestamp()
    start = prices.index.searchsorted(first,side='left')-1
    end = prices.index.searchsorted(dates,side='left')-1
    k = prices.index.searchsorted(BREAK,side='left')
    ok = (start>=0)&(end>start)&~((start<k)&(end>=k))
    i,j = start[ok],end[ok]
    values = prices.to_numpy()
    moves = np.log(values[j]/values[i])
    out.loc[ok,prices.columns] = (17*moves-moves.sum(axis=1,keepdims=True))/16
    out.loc[ok,'has_drift'] = 1.
    out.loc[ok,'duration'] = (prices.index[j]-prices.index[i]).days
    return out


def attach(x,z,days):
    dates = pd.DatetimeIndex(sorted(x.date.unique()))
    tickers = sorted(days)
    x = x.copy()
    prices = pd.DataFrame({k:days[k].price for k in tickers}).reindex(dates)
    drift = displacement(dates,prices)
    rv = x.pivot(index='date',columns='ticker',values='rv')
    logs = np.log(rv.where(rv.gt(0)&np.isfinite(rv)))
    logs.loc[logs.index==BREAK] = np.nan
    rows = []
    for t,g in x.groupby('ticker'):
        if not g.date.is_monotonic_increasing or g.date.duplicated().any():
            raise ValueError('own calendar')
        index = pd.DatetimeIndex(g.date)
        personal = days[t].reindex(index)
        u = pd.DataFrame(index=index)
        u['log_last'] = logs[t].reindex(index).shift()
        # Sum identical historical rows in the same order under physical truncation.
        peers = np.ascontiguousarray(logs.drop(columns=t).to_numpy())
        u['log_market'] = pd.Series(peers.mean(1),index=logs.index).reindex(index).shift()
        u['log_T'] = np.log(personal['T'].where(personal['T'].gt(0))).shift()
        u['end_share'] = personal.uc.shift()
        u['drift'] = drift[t]
        u['abs_drift'] = u.drift.abs()
        u[['has_drift','duration']] = drift[['has_drift','duration']]
        u['dom'],u['length'] = index.day,index.days_in_month
        angle = 2*np.pi*(index.month-1)/12
        u['sin_month'],u['cos_month'] = np.sin(angle),np.cos(angle)
        calendars = [calendar_features(tuple(index),h).add_suffix(f'_{h}') for h in HS]
        out = pd.concat([u,*calendars],axis=1)
        out.index = g.index
        rows.append(out)
    x = x.join(pd.concat(rows))
    return x,z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one'),days


@lru_cache(None)
def prepare(end):
    x,z,_ = mem.prepare(end)
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id=='S02'].set_index(['block','ticker'])
    sha = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    days = {}
    for t in sorted(x.ticker.unique()):
        bars = flow530.read(t,end,ref)
        if flow530.day.audit.digest(bars)!=sha.loc[(end,t),'sha256']:
            raise ValueError('S02 snapshot')
        days[t] = daily(bars)
    return attach(x,z,days)


def checks(x,days,branch,year):
    checks,mechanisms = [],[]
    outputs = {}
    for h in HS:
        events = {}
        for t,g in x.groupby('ticker'):
            tp = g.date.shift(-h)
            ix = (g.date.dt.year==year)&(tp.dt.year==year)&g[f'p_{h}'].notna()
            f = g[ix]
            truth = np.array([int(v==boundary(v.year,v.month)) for v in tp[ix]])
            q,p,u = [f[f'{k}_{h}'].to_numpy() for k in ('q','p','f0')]
            checks.append(dict(branch=branch,h=h,ticker=t,n=len(f),hits=truth.sum(),
                               brier_q=np.mean((q-truth)**2),brier_p=np.mean((p-truth)**2),
                               brier_f0=np.mean((u-truth)**2),
                               qx=(f[f'q0_{h}']*f.abs_drift>0).sum(),
                               px=(f[f'p0_{h}']*f.abs_drift>0).sum(),
                               false=((p>0)&(truth==0)).sum()))
            use = ix & g.has_drift.eq(1.) & (tp.dt.month==g.date.dt.month) & tp.ne(BREAK)
            events[t] = pd.Series(g.loc[use,'drift'].to_numpy(),index=tp[use])
            if t not in outputs:
                outputs[t] = days[t][['uc','ec','rc']]
        def measure(d):
            if any(d not in events[t] or d not in outputs[t].index for t in events):
                return np.full(3,np.nan)
            drift = np.array([events[t].at[d] for t in events])
            uc,ec,rc = np.stack([outputs[t].loc[d].to_numpy() for t in events]).T
            if not np.isfinite(uc+ec+rc).all():
                return np.full(3,np.nan)
            return np.array([uc.mean(),ec.mean(),np.mean(-drift*(17*rc-rc.sum())/16)])
        for m in range(1,13):
            d = boundary(year,m)
            u,e,r = measure(d)-measure(d-pd.Timedelta(days=7))
            mechanisms.append(dict(branch=branch,h=h,month=d.strftime('%Y-%m'),uc=u,ec=e,reverse=r))
    return checks,mechanisms
