"""Financial dates, calendar gaps and signed paths of already executed trades."""
from collections import defaultdict
import math
import numpy as np
import pandas as pd
from candidate.numbers import near, reconcile
from candidate.agreement import positions
from candidate.storage import require,BASE
from r05_adapter import PAPERS,TRADE,END
from capital05_money import WEIGHT
from revision_market_author import context,drawdown
from revision_market_author_book import path
from revision_market_check_labels import labels,drawdowns
from revision_market_check_paths import trace

DAY = ('net','exp','rf','xs','gn','gi','b','dv','u','fee','forced','open_day')
SESSION = ('net','gn','gi','b','dv','u','fee')
TRADE_FIELDS = 't entry exit night status net width bars nights lo hi lc hc one three six evening first'.split()


def regimes(tables,role):
    frames = {p:b for p,b in tables['positions'].groupby('ticker',sort=True)}
    dates = sorted(pd.Timestamp(k) for k in tables['positions'].den.unique())
    require(set(frames)==set(PAPERS) and pd.DatetimeIndex(dates).equals(
        pd.DatetimeIndex(tables['source_calendar'].date)),'label calendar')
    data = context(frames) if role=='author' else labels(frames,dates)
    require(not data.duplicated(['t','d']).any(),'duplicated labels')
    for key in ('regime','vol','liq'):
        data[key] = data[key].fillna(-2).astype(int)
    return data


def tape(raw,peer):
    ts = pd.DatetimeIndex(raw.vremya)
    require(ts.is_unique and ts.is_monotonic_increasing and ts.min()>=pd.Timestamp('2014-01-01')
            and ts.max()<END+pd.Timedelta(days=1),'calendar')
    unit = raw.position.to_numpy(float)
    require(not unit[ts<TRADE].any(),'warm-up')
    prev = np.r_[0.,unit[:-1]]
    turnover = np.abs(unit-prev)
    o,c = raw.open.to_numpy(float),raw.close.to_numpy(float)
    prior = np.r_[o[0],c[:-1]]
    if peer:
        body,gap = np.zeros(len(o)),np.zeros(len(o))
        for k in np.flatnonzero(unit):
            body[k] = unit[k]*math.log(c[k]/o[k])
        for k in np.flatnonzero(prev):
            gap[k] = prev[k]*math.log(o[k]/prior[k])
    else:
        body = unit*np.log(c/o)
        gap = prev*np.log(o/prior)
    overnight = np.r_[True,raw.den.to_numpy()[1:]!=raw.den.to_numpy()[:-1]]
    fee = .0005*turnover
    dv = prev*.87*raw['div'].to_numpy(float)
    frame = pd.DataFrame(dict(d=ts.normalize(),h=np.searchsorted([11,14,18],ts.hour,side='right'),
        carry=prev,end=unit,gn=gap*overnight,gi=gap*~overnight,b=body,dv=dv,u=turnover,
        fee=fee,net=(gap+dv)+body-fee,buy=(unit>prev).astype(int),sell=(unit<prev).astype(int)))
    return frame


def path_check(b,j,k):
    """Build unit marks directly on the held interval, closing at the observed open."""
    last = len(b) if k is None else k+1
    rows = []
    value = 0.
    for n,r in enumerate(b.iloc[j:last].itertuples()):
        x,y = int(n>0),int(j+n!=k)
        gap = math.log(r.open/prior) if x else 0.
        close = math.log(r.close/r.open) if y else 0.
        payout,fee = x*.87*r.div,.0005*abs(y-x)
        value += (gap+payout)+close-fee
        rows.append(dict(date=r.den,x=x,y=y,gn=gap,gi=0.,dv=payout,fee=fee,b=close,
                         low=r.low,high=r.high,open=r.open))
        prior = r.close
    marks = trace(rows,value)
    return tuple(marks[k] for k in 'bars nights lo hi lc hc lo_at hi_at one three six evening first'.split())+(value,)


def category(book,tables):
    if book==BASE:
        return {(r.ticker,r.vhod):(True,'CLOSED' if pd.notna(r.vyhod) else 'CENSORED')
                for r in tables['trades'].itertuples()}
    orders,_ = positions(tables)
    return {(r.ticker,r.entry):(bool(r.night),r.result) for r,t in orders.values() if t is not None}


def paths(p,b,bar,weight,events,trades,widths,peer):
    indices = pd.DatetimeIndex(b.vremya)
    require(np.isin(bar.end,[0.,weight]).all(),'notional')
    forced,unclosed = np.zeros(len(b)),np.zeros(len(b))
    trade_rows = []
    for r in trades:
        night,status = events.pop((p,r.vhod))
        j = indices.get_loc(r.vhod)
        k = None if pd.isna(r.vyhod) else indices.get_loc(r.vyhod)
        last = len(b) if k is None else k+1
        require(r.ves==weight and bar.buy.iat[j]==1 and
                (k is None or bar.sell.iat[k]==1) and r.barov==(last-j-int(k is not None)),'bar clock')
        amount = bar.net.iloc[j:last].to_numpy(float)
        near(math.fsum(amount),r.rezultat)
        if not night and status in ('FORCED_OVERNIGHT','CENSORED'):
            target = forced if status=='FORCED_OVERNIGHT' else unclosed
            target[j:last] = amount
        result = (path_check if peer else path)(b,j,k)
        n,roll,*values = result
        near(weight*values.pop(),r.rezultat)
        require(n==r.barov and (night or status in ('CENSORED','FORCED_OVERNIGHT') or roll==0),'holding')
        del values[4:6]  # intra-bar ordering is unknown
        marks = [None if v is None else v*weight for v in values]
        trade_rows.append((p,r.vhod,r.vyhod,night,status,r.rezultat,widths[r.vhod],n,roll,*marks))
    bar['forced'],bar['open_day'] = forced,unclosed
    return trade_rows


def exposure(q,frame,dates,peer):
    if peer:
        dates2 = frame.d.to_numpy()
        left = np.r_[0,np.flatnonzero(dates2[1:]!=dates2[:-1])+1]
        avg = np.add.reduceat(frame.end.to_numpy(),left)/np.diff(np.r_[left,len(frame)])
        value = np.maximum(avg,frame.carry.to_numpy()[left])
        q['exp'] = pd.Series(value,index=dates2[left]).reindex(dates,fill_value=0)
    else:
        groups = frame.groupby('d')
        q['exp'] = np.maximum(groups.carry.first(),groups.end.mean()).reindex(dates,fill_value=0)


def collect(index,book,tables,role,labels):
    peer = role=='independent'
    weight = 1. if book==BASE else WEIGHT
    events = category(book,tables)
    summary = reconcile(tables)
    daily,hours,sales = [],[],[]
    terms = tables['dni'].loc[lambda q:q.den>=TRADE]
    dates = pd.DatetimeIndex(sorted(terms.den.unique()))
    rate = tables['rate'].set_index('date').rate.reindex(dates)*dates.to_series().diff().dt.days.fillna(1)/365
    require(rate.notna().all(),'rate availability')
    raw = defaultdict(list)
    widths = defaultdict(int)
    for row in tables['trades'].itertuples():
        raw[row.ticker].append(row)
        widths[row.vhod] += 1
        if pd.notna(row.vyhod):
            widths[row.vyhod] -= 1
    occupied = 0
    for stamp in sorted(widths):
        occupied += widths[stamp]
        require(0<=occupied<=17,'overlapping campaigns')
        widths[stamp] = occupied
    for p,b in tables['positions'].groupby('ticker',sort=True):
        b = b.reset_index(drop=True)
        a = tape(b,peer)
        sales.extend(paths(p,b,a,weight,events,raw[p],widths,peer))
        a = a.loc[a.d>=TRADE]
        group = a.groupby('d')
        q = group[[*SESSION,'forced','open_day','buy','sell']].sum().reindex(dates,fill_value=0)
        q['present'] = dates.isin(group.size().index).astype(int)
        exposure(q,a,dates,peer)
        obs = terms.loc[terms.ticker==p].set_index('den')
        require(set(obs.index)==set(a.d),'day coverage')
        obs = obs.reindex(dates,fill_value=0)
        for k,v in zip(('net','exp','fee','u','buy'),('net','eksp','komissiya','oborot','vhody')):
            np.testing.assert_allclose(q[k],obs[v],rtol=0.,atol=2.e-12)
            q[k] = obs[v]
        q['i'],q['d'],q['t'] = index,dates.strftime('%Y-%m-%d'),p
        q['rf'] = q.exp*rate
        q['xs'] = q.net-q.rf
        daily.append(q)
        hours.append(a.loc[(a.carry+a.end)>0].groupby('h')[list(SESSION)].sum())
    d = pd.concat(daily,ignore_index=True)
    require(not events and len(d)==len(labels),'unmatched campaign or calendar')
    require(d[['t','d']].equals(labels[['t','d']].reset_index(drop=True)),'aligned contexts')
    d[['regime','vol','liq']] = labels[['regime','vol','liq']].to_numpy()
    h = pd.concat(hours).groupby(level=0).sum().reindex(range(4),fill_value=0)
    t = pd.DataFrame(sales,columns=TRADE_FIELDS)
    if t.empty:
        t = t.astype({'entry':'datetime64[ns]','exit':'datetime64[ns]','net':'float64','night':'bool'})
    near(math.fsum(d.net)/17,math.fsum(t.net)/17)
    near(math.fsum(d.net)/17,math.fsum(h.net)/17)
    j = drawdowns(d) if peer else drawdown(index,d)
    return d,h,t,j,summary
