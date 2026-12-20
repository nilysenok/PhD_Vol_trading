"""Descriptive presentations of the two compared publications. No new trading actions."""
import math
from math import fsum
import numpy as np
import pandas as pd
from cashflow import PATHS
from envelope import require,SYMBOLS


def add_groups(f):
    f = f.copy()
    dt = pd.to_datetime(f.d)
    f['year'] = dt.dt.year
    f['quarter'] = dt.dt.to_period('Q').astype(str)
    f['period'] = f.d.str[:7]
    f['month'] = dt.dt.month
    f['part'] = np.where(f.year<=2018,'R1','R2')
    f['all'] = 'R'
    return f


def pieces(frame,fields):
    for field in fields:
        for (i,key),x in frame.groupby(['i',field],dropna=False,sort=True):
            yield dict(p=PATHS[int(i)],field=field,key='NA' if pd.isna(key) else str(key)),x


def daily(frame,hour=False):
    keys = ['all','h','part'] if hour else 'all t year quarter period month part regime vol liq phase losses'.split()
    out = []
    for key,x in pieces(frame,keys):
        active = x if hour else x[x.exp>0]
        gains,losses = x.net[x.net>0],x.net[x.net<0]
        values = {k:fsum(x[k]) for k in 'gn gi b dv u fee net rf xs exp buy sell'.split() if k in x}
        out.append(dict(**key,**values,n=len(x),dates=x.d.nunique(),active=len(active),
                        active_dates=active.d.nunique(),wins=int((active.net>0).sum()),
                        positive=len(gains),negative=len(losses),zero=len(x)-len(gains)-len(losses),
                        plus=fsum(gains),minus=fsum(losses)))
    return pd.DataFrame(out)


def trades(t,r):
    t = t.copy()
    if t.empty:
        return pd.DataFrame(),pd.DataFrame()
    t['d'] = t.entry.str[:10]
    t = add_groups(t.merge(r,on=['t','d'],validate='many_to_one'))
    t['minutes'] = (pd.to_datetime(t.exit)-pd.to_datetime(t.entry)).dt.total_seconds()/60.
    t['overnight'] = np.minimum(t.nights,2)
    t['mark'] = t.exit.isna()
    t['sign'] = np.sign(t.net)
    t['hour'] = pd.to_datetime(t.entry).dt.hour
    t['gross'] = t.net+t.fee
    t['k'] = t.net*(1-t.w5)
    sums,distrib = [],[]
    for key,x in pieces(t,'all t year hour part regime vol liq overnight mark sign width'.split()):
        amounts = {k:fsum(x[k]) for k in ('net','gross','fee','xs','k')}
        sums.append(dict(**key,**amounts,n=len(x),turn=int(((x.gross>0)&(x.net<=0)).sum()),
                         omitted=int(x.w5.sum()),unclosed=int(x.exit.isna().sum())))
        for field in 'net minutes bars nights lo hi lc hc one three six evening first'.split():
            vals = sorted(x[field].dropna())
            n = len(vals)
            quantiles = [vals[math.ceil(q*n)-1] if vals else None for q in (.1,.5,.9)]
            distrib.append(dict(**key,measure=field,n=len(x),available=n,mean=fsum(vals)/n if n else None,
                                 q10=quantiles[0],median=quantiles[1],q90=quantiles[2]))
    return pd.DataFrame(sums),pd.DataFrame(distrib)


def risk(d,j):
    results,counts,matrix = [],[],[]
    for i,x in d.groupby('i'):
        money = x.pivot(index='d',columns='t',values='net').sort_index()
        require(list(money)==SYMBOLS,'ticker grid')
        loss = (money<0).astype(int)
        counts.extend(dict(p=PATHS[i],n=count,dates=int((loss.sum(axis=1)==count).sum())) for count in range(18))
        both = loss.T.dot(loss)
        for t in SYMBOLS:
            matrix.append(dict(p=PATHS[i],ticker=t,**{u:int(both.loc[t,u]) for u in SYMBOLS}))
        for raw in j[j.i==i].to_dict('records'):
            rec = dict(p=PATHS[i],**raw)
            for name,start,end in [('fall',raw['peak'],raw['bottom']),('wait',raw['bottom'],raw['recovery'])]:
                end = end if pd.notna(end) else '2021-12-30'
                rec[name+'_sessions'] = int(((money.index>start)&(money.index<=end)).sum()) if pd.notna(start) else None
                rec[name+'_days'] = (pd.Timestamp(end)-pd.Timestamp(start)).days if pd.notna(start) else None
            results.append(rec)
    return dict(drawdown=pd.DataFrame(results),loss_counts=pd.DataFrame(counts),loss_pairs=pd.DataFrame(matrix))


def subgroups(data,analysis):
    d,h = data['D'],data['H']
    regimes = data['R']
    d = add_groups(d.merge(regimes,on=['t','d'],validate='many_to_one'))
    require(len(d)==len(data['D']),'labels')
    d['losses'] = (d.net<0).groupby([d.i,d.d]).transform('sum')
    d['phase'] = np.select([(d.buy>0)&(d.sell>0),d.buy>0,d.sell>0,d.exp>0],
                           ['both','purchase','sale','held'],default='inactive')
    h = add_groups(h)
    h['h'] = h.h.astype(str)
    h = pd.concat([h,h.assign(h=h.part+'-'+h.h)],ignore_index=True)
    split = daily(h.iloc[:len(h)//2],True)
    by_part = daily(h.iloc[len(h)//2:],True)
    if not by_part.empty:
        split = pd.concat([split,by_part[by_part.field=='h']],ignore_index=True)
    tstats,quants = trades(data['T'],regimes)
    result = dict(days=daily(d),hours=split,trades=tstats,quantiles=quants,**risk(d,data['J']))
    for field in ('year','quarter'):
        rows = d.groupby(['i','t',field]).net.agg(fsum).reset_index()
        rows['p'] = rows.i.map(dict(enumerate(PATHS)))
        result['ticker_'+field] = rows
    return result


def signals(analysis):
    out = {}
    f = analysis['flow']
    rows = []
    for key,x in f.groupby(['p','route','first']):
        row = dict(zip(['p','route','first'],key))
        row.update(n=len(x),dates=x['at'].dt.normalize().nunique(),tickers=x.i.nunique())
        for field in ['wait_signal','wait_open','held','delay','gap']:
            values = x[field].dropna()
            row[field+'_n'] = len(values)
            row[field+'_mean'] = fsum(values)/len(values) if len(values) else None
            row[field+'_max'] = values.max() if len(values) else None
        rows.append(row)
    out['execution'] = pd.DataFrame(rows)
    n = analysis['night']
    out['evening'] = n.groupby(['p','slice','result','cause'],dropna=False).size().reset_index(name='n')
    pair = analysis['pair']
    out['state'] = pair.groupby('p ft fp gt gp bt bp e side'.split()).size().reset_index(name='n')
    joined = analysis['joint']
    out['both'] = joined.assign(both=(joined.nu>0)&(joined.nv>0)).groupby(['p','both']).agg(
        n=('d','size'),sum_u=('sum_u',fsum),sum_v=('sum_v',fsum)).reset_index()
    return out
