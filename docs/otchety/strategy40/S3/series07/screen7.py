"""Eligibility, timing and accounting for the USD diagnostic, separate from actual books."""
from datetime import datetime,time
from collections import Counter
import math
import numpy as np
from flow7 import admit7,digest,s
from admit7 import cond as c
import predictions7


def projection(view,dates):
    table = np.zeros((len(dates),5))
    counts = Counter()
    seen = None
    for i,day in enumerate(dates):
        if day<admit7.clock.FIRST:
            continue
        latest = view(day,n=2)
        if not latest:
            counts['missing'] += 1
            continue
        (a,p),(b,q) = latest
        assert a<b<day
        repeated = b==seen
        seen = b
        if repeated:
            counts['repeat'] += 1
            continue
        if (day-b).days>4 or (b-a).days>4:
            counts['old'] += 1
            continue
        counts['pair'] += 1
        table[i,:3] = 1,(q>p)-(q<p),math.log(float(q/p))
        triple = view(day,n=3)
        if triple:
            assert triple[1:]==latest
            t,r = triple[0]
            if (a-t).days<=4:
                counts['triple'] += 1
                table[i,3:] = 1,(p>r)-(p<r)
    return table,dict(counts)


def panel(d,base,dates,fx):
    result,unresolved,prior = [],[],{}
    stats = Counter()
    assert np.isin(fx[:,0],[0,1]).all() and not fx[fx[:,0]==0].any()
    for i in np.flatnonzero(d['row']):
        day = dates[i]
        assert admit7.clock.FIRST<=day<=admit7.clock.LAST
        def stamp(h,s=0):
            return datetime.combine(day,time(h,0,s),tzinfo=c.CLOCK)
        pool = d['fresh'][i-2:i].all(0)
        if pool.sum()<9:
            stats['market_missing_days'] += 1
            continue
        ratio = np.log(d['c'][i-1,pool]/d['c'][i-2,pool])
        median = float(np.median(ratio))
        for j in np.flatnonzero(base[i]&d['hour_k'][i,0]):
            ticker = str(s.o.T[j])
            stats['hour_signal'] += 1
            h = d['hh'][i-1,j]
            opening = d['hour_o'][i-1,0,j]
            first = d['hour_c'][i,0,j]
            if not d['fresh'][i-6:i,j].all() or not all(
                    np.isfinite(v) and v>0 for v in (h,opening,first,d['hour_o'][i,0,j])):
                stats['features_missing'] += 1
                continue
            yday = d['c'][i-1,j]
            r = math.log(yday/d['c'][i-2,j])
            x = (r,math.log(yday/d['c'][i-6,j]),median,math.log(opening/d['c'][i-2,j]),
                 float(h),day.weekday(),day.day,float(fx[i,0]))
            z = (fx[i,2],fx[i,2]*r,fx[i,2]*median)
            entry,finish = d['hour_o'][i,[2,8],j]
            paid = np.isfinite(entry) and entry>0
            if paid and not (np.isfinite(finish) and finish>0):
                stats['censored'] += 1
                unresolved.append((day.isoformat(),ticker))
                continue
            stats['paid' if paid else 'missed'] += 1
            prior[day,ticker] = 100*math.log(entry/first) if paid else 0.
            result.append(c.Opportunity(ticker,x,z,stamp(11),stamp(0),stamp(0),stamp(11,1),
                          stamp(12) if paid else None,stamp(18) if paid else None,stamp(19),
                          100*math.log(finish/entry) if paid else 0.,.1,.1 if paid else 0.))
    return result,dict(stats),unresolved,prior


def before(n,folder,view,dates,d,base):
    fx,coverage = projection(view,dates)
    evidence = dict(coverage=coverage,family=admit7.family(n))
    if n==310:
        screens = {}
        for label,feed in (('normal',fx),('late',np.vstack((np.zeros((1,5)),fx[:-1])))):
            rows,stats,unresolved,prior = panel(d,base,dates,feed)
            path = folder/(label+'.npz')
            scores = predictions7.measure(rows,path,prior)
            screens[label] = dict(stats=stats,unresolved=unresolved,results=scores,sha=digest(path))
        evidence['screens'] = screens
    fx.setflags(write=False)
    return dict(evidence=evidence,features=dict(fx=fx))
