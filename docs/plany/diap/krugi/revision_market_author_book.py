"""Observed paths, exposure and signal funnels. Inputs are already saved decisions."""
import math
import numpy as np
import pandas as pd
from revision_market_author_io import need,sha,BASKET

BEGIN,END = pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')
STEP = pd.Timedelta(minutes=10)
TOL = 2.e-12
RANGE = range(12)


def equal(x,y,label):
    need(np.allclose(x,y,rtol=0,atol=TOL),label)


def frame(rows,fields):
    out = pd.DataFrame.from_records(rows,columns=fields.split())
    floats = {'wait','fill','lo','hi','lc','hc','one','three','six','evening','first','cov',
              'corr','share','limit','at_value','best','last','gain'}
    return out.astype({k:'float64' for k in floats.intersection(out.columns)})


def iso(x):
    return x.isoformat() if not pd.isna(x) else None


def bind(tables):
    pos = tables['positions']
    tapes = {}
    hashes = {}
    for ticker,b in pos.groupby('ticker',sort=True):
        z = b.reset_index(drop=True)
        ts = pd.DatetimeIndex(z.vremya)
        need(len(ts)>0 and ts.tz is None and not ts.hasnans and
             ts[0]>=pd.Timestamp('2014-01-01') and ts[-1]<END+pd.Timedelta(days=1)
             and (np.diff(ts.as_unit('ns').asi8)>=STEP.value).all(),'grid',ticker)
        cols = [k for k in ('open','close','div','high','low','volume') if k in z]
        values = z[cols].to_numpy(float)
        need(np.isfinite(values).all() and (values[:,:2]>0).all() and z.position.isin([0,1]).all()
             and not z.position[ts<BEGIN].any(),'price or weight')
        if 'high' in z and 'low' in z:
            need((z.high>=np.maximum(z.open,z.close)).all() and (z.low>0).all() and
                 (z.low<=np.minimum(z.open,z.close)).all(),'bad geometry')
        if 'volume' in z:
            need((z.volume>=0).all(),'negative volume')
        hashes[ticker] = (cols,sha(ts.asi8.tobytes()),sha(values.tobytes()))
        tapes[ticker] = z
    need(sorted(tapes)==BASKET and sum(map(len,tapes.values()))==len(pos),'basket')
    dates = pd.DatetimeIndex(pos.vremya).normalize().unique().sort_values()
    dates = dates[dates>=BEGIN]
    original = tables['rate'].set_index('date').rate.astype(float).sort_index()
    calendar = pd.DatetimeIndex(original.index)
    need(calendar.is_unique and not calendar.hasnans and calendar.tz is None
         and (calendar==calendar.normalize()).all() and (calendar>=pd.Timestamp('2014-01-01')).all()
         and (calendar<=END).all(),'rate dates')
    rate = original.reindex(dates)
    need(np.isfinite(rate).all(),'rate availability')
    hashes['rate'] = (sha(calendar.as_unit('ns').asi8.tobytes()),sha(original.to_numpy().tobytes()))
    return hashes,tapes,rate


def flows(b):
    times = pd.DatetimeIndex(b.vremya)
    d = times.normalize()
    y = b.position.to_numpy(float)
    x = np.r_[0.,y[:-1]]
    o,c = b.open.to_numpy(float),b.close.to_numpy(float)
    night = np.r_[True,d[1:]!=d[:-1]]
    gap,body = np.zeros(len(o)),np.zeros(len(o))
    for j in np.flatnonzero(x):
        gap[j] = math.log(float(o[j])/float(c[j-1]))
    for j in np.flatnonzero(y):
        body[j] = math.log(float(c[j])/float(o[j]))
    dv = x*.87*b['div'].to_numpy(float)
    turnover = abs(y-x)
    return pd.DataFrame(dict(day=d,h=np.searchsorted([11,14,18],times.hour,side='right'),
        carry=x,end=y,gn=gap*night,gi=gap*~night,b=body,
        dv=dv,u=turnover,fee=turnover*.0005,net=((gap+dv)+body)-turnover*.0005,
        buy=y>x,sell=y<x))


def panel(i,ts,rate,rows):
    saved = rows.loc[rows.den>=BEGIN].set_index(['ticker','den'])
    need(saved.index.is_unique and set(saved.index.get_level_values(0))==set(BASKET),'daily inventory')
    result,session = [],[]
    days = rate.index
    rf = rate*days.to_series().diff().dt.days.fillna(1.)/365
    cash = ['gn','gi','b','dv','u','fee']
    for t,b in ts.items():
        a = flows(b)
        a = a.loc[a.day>=BEGIN]
        groups = a.groupby('day')
        q = groups[cash+['net','buy','sell']].agg(math.fsum).reindex(days,fill_value=0)
        q[['buy','sell']] = q[['buy','sell']].astype(int)
        q['present'] = days.isin(groups.size().index).astype(int)
        q['carry'] = groups.end.last().reindex(days).ffill().shift().fillna(0.)
        q['exp'] = np.maximum(q.carry,groups.end.mean().reindex(days,fill_value=0))*q.present
        observed = saved.loc[t]
        need(observed.index.isin(days).all() and (q.index[q.present==1].isin(observed.index)).all(),
             'daily inventory',t)
        observed = observed.reindex(days,fill_value=0)
        equal(q.exp,observed.eksp,'exposure')
        equal(q.net,observed.net,'daily money')
        need((observed.net[q.present==0]==0).all() and (observed.eksp[q.present==0]==0).all(),
             'absent accrual')
        q['net'],q['exp'] = observed.net,observed.eksp
        q['rf'] = q.exp*rf
        q['xs'] = q.net-q.rf
        q['i'],q['t'],q['d'] = i,t,days.strftime('%Y-%m-%d')
        result.append(q)
        h = a.loc[(a.carry+a.end)>0].groupby(['day','h'])[cash+['net']].agg(math.fsum).reset_index()
        h['i'],h['t'],h['d'] = i,t,h.day.dt.strftime('%Y-%m-%d')
        session.append(h)
    D = pd.concat(result,ignore_index=True)['i t d present carry exp gn gi b dv u fee net rf xs buy sell'.split()]
    H = pd.concat(session,ignore_index=True)['i t d h gn gi b dv u fee net'.split()]
    return D,H


def funnel(i,books,tapes):
    old = i<4
    def key(r):
        return (r.ticker,r.decision_time,r.route) if old else r.source_id
    def index(tab):
        rows = list(books[tab].itertuples())
        out = {key(r):r for r in rows}
        need(len(out)==len(rows),'duplicated',tab)
        return out
    decisions,orders = index('decisions'),index('orders')
    ledger,transitions = {},set()
    for r in books['ledger'].itertuples():
        k = key(r),r.x
        need(k not in ledger and r.timestamp==tapes[r.ticker].vremya.iat[r.bar]
             and r.x==tapes[r.ticker].position.iat[r.bar],'bad fill')
        ledger[k] = r.timestamp
        transitions.add((r.ticker,r.bar))
    expected = {(t,int(j)) for t,b in tapes.items() for j in np.flatnonzero(np.diff(b.position,prepend=0.))}
    need(expected==transitions and len(expected)==len(ledger),'ledger coverage')
    grids = {t:pd.DatetimeIndex(b.vremya) for t,b in tapes.items()}
    horizon = max(idx[-1] for idx in grids.values())+STEP
    values = []
    for e in books['events'].itertuples():
        t,at = e.ticker,e.signal_time
        if at<BEGIN and old:
            continue
        k = (t,at,'NIGHT') if old else e.source_id
        r = decisions.pop(k)
        need(r.ticker==t and at==r.decision_time and grids[t][e.bar]==at-STEP,'signal identity')
        if at<BEGIN:
            need(not r.selected,'warmup')
            continue
        day = e.reason=='day'
        d = at.normalize()
        left = at if day else d+pd.Timedelta(minutes=1100)
        right = d+pd.Timedelta(minutes=1070 if day else 1140)
        j = int(grids[t].searchsorted(left))
        available = j<len(grids[t]) and grids[t][j]<right
        opp = 'available' if available else 'pending' if horizon<right else 'expired'
        b = tapes[t]
        wait = math.log(float(b.open.iat[j])/float(b.close.iat[e.bar])) if available else None
        entry = ledger.pop((k,1.),None)
        sale = ledger.pop((k,0.),None)
        status = 'none'
        if r.selected:
            order = orders.pop(k)
            status = order.status
            want = ('div' if b.zapret_div.iat[j] else 'filled') if available else opp
            need(status==want and (order.bar if old else order.open_bar)==(j if available else -1),'order')
        need((status=='filled')==(entry is not None) and (entry is None or entry==grids[t][j]),'fill')
        values.append((i,t,iso(at),'day' if day else 'night',r.reason,int(r.selected),status,
                       iso(entry),iso(sale),wait,0. if entry is not None else None,opp))
    need(not decisions and not orders and not ledger,'orphan')
    return frame(values,'i t signal route reason selected status entry exit wait fill opportunity')


def path(b,first,end):
    active = end is None
    last = len(b)-1 if active else end
    highs = 'high' in b and 'low' in b
    a = b.iloc[first:last+1]
    cum = 0.
    marks = [(0.,'0/zero')]
    closed = [0.]
    evening = first_open = None
    nights = 0
    day = None
    for j,r in enumerate(a.itertuples()):
        d = r.vremya.date()
        exit_now = not active and first+j==end
        if j:
            cum += math.log(r.open/prev)+.87*r.div
            if d!=day:
                nights += 1
                if nights==1:
                    first_open = cum
        marks.append((cum,f'{j}/pre'))
        if j==0 or exit_now:
            cum -= .0005
        marks.append((cum,f'{j}/post'))
        if exit_now:
            if nights==0:
                evening = None
            break
        if highs:
            marks.extend((cum+math.log(price/r.open),f'{j}/range') for price in (r.low,r.high))
        cum += math.log(r.close/r.open)
        marks.append((cum,f'{j}/close'))
        closed.append(cum)
        if nights==0:
            evening = cum
        day,prev = d,r.close
    lo,la = min(marks,key=lambda x:x[0])
    hi,ha = max(marks,key=lambda x:x[0])
    if not highs:
        lo = hi = la = ha = None
    return (len(closed)-1,nights,lo,hi,min(min(closed),cum),max(max(closed),cum),la,ha,
            *(closed[k] if k<len(closed) else None for k in (1,3,6)),evening,first_open,cum)


def trades(i,tables,tapes,D,F):
    fills = {(r.t,r.entry):r.exit for r in F.itertuples() if r.status=='filled'}
    chosen = {(r.ticker,iso(r.vhod)) for r in tables['best5_selected'].itertuples()}
    need(len(chosen)==len(tables['best5_selected']),'w5 duplicate')
    grids = {t:pd.DatetimeIndex(b.vremya) for t,b in tapes.items()}
    daily = {t:q.set_index('d') for t,q in D.groupby('t')}
    width = tables['ledger'].copy()
    width['step'] = 2*width.x-1.
    counts = width.groupby('timestamp').step.sum().sort_index().cumsum()
    values = []
    need(not tables['trades'].assign(_date=tables['trades'].vhod.dt.normalize()).duplicated(
        ['ticker','_date']).any(),'same-date reuse')
    for r in tables['trades'].itertuples():
        t = r.ticker
        k = t,iso(r.vhod)
        need(fills.pop(k)==iso(r.vyhod),'exit linkage')
        g = grids[t]
        info = path(tapes[t],g.get_loc(r.vhod),None if pd.isna(r.vyhod) else g.get_loc(r.vyhod))
        bars,nights,*rest = info
        equal(rest.pop(),r.rezultat,'path amount')
        need(bars==r.barov and (rest[0] is None or
            (rest[0]<=min(0.,r.rezultat)+TOL and rest[1]>=max(0.,r.rezultat)-TOL)),'range')
        last = iso(r.vyhod)[:10] if not pd.isna(r.vyhod) else str(END.date())
        segment = daily[t].loc[k[1][:10]:last]
        equal(math.fsum(segment.net),r.rezultat,'campaign net')
        flag = int(k in chosen)
        chosen.discard(k)
        values.append((i,t,k[1],iso(r.vyhod),r.rezultat,math.fsum(segment.fee),
                       math.fsum(segment['xs']),flag,bars,nights,int(counts[r.vhod]),*rest))
    need(not fills and not chosen,'missing purchase')
    equal(math.fsum(row[4] for row in values),math.fsum(D.net),'book amount')
    return frame(values,'i t entry exit net fee xs w5 bars nights width lo hi lc hc lo_at hi_at one three six evening first')
