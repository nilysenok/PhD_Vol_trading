"""Only today's released rate pair. Separate the query from the settled outcome."""
from collections import Counter,defaultdict
from dataclasses import replace
from datetime import datetime,time
import math
import numpy as np
from flow8 import admit8,digest,s
from admit8 import cond as c
import predictions8


def projection(view,dates):
    table=np.zeros((len(dates),5))
    publications=[None]*len(dates)
    count=Counter()
    last=()
    for i,day in enumerate(dates):
        if day<admit8.clock.FIRST:
            continue
        rows=view(day)
        assert rows[:len(last)]==last
        new=len(rows)-len(last)
        last=rows
        if not new:
            count['repeat' if last else 'missing']+=1
            continue
        count['released']+=new
        count['packages']+=int(new>1)
        if len(rows)<2:
            count['singleton']+=1
            continue
        (p,u,a,_),(q,v,b,_)=rows[-2:]
        assert p<q<day and u<v<q and u<p
        age=(day-q).days
        if age>7 or (v-u).days>10:
            count['old']+=1
            continue
        table[i]=(1,(b>a)-(b<a),float(b-a),age,float(a))
        publications[i]=q
        count['known']+=1
        count['zero']+=int(a==b)
    return table,publications,dict(count)


def stamp(day,h,sec=0):
    return datetime.combine(day,time(h,0,sec),tzinfo=c.CLOCK)


def queries(d,base,dates,feed):
    """No price or state after the first hour enters this function."""
    stats=defaultdict(Counter)
    result=[]
    assert np.isin(feed[:,0],(0,1)).all() and not feed[feed[:,0]==0].any()
    for i in np.flatnonzero(d['row']):
        day=dates[i]
        assert admit8.clock.FIRST<=day<=admit8.clock.LAST and i>=6
        prices=d['c'][i-6:i]
        pool=d['fresh'][i-6:i].all(0)&(np.isfinite(prices)&(prices>0)).all(0)
        market=float(np.median(np.log(prices[-1,pool]/prices[0,pool]))) if pool.sum()>=9 else None
        for j in np.flatnonzero(base[i]&d['hour_k'][i,0]):
            ticker=str(s.o.T[j])
            n=stats[ticker]
            n['signal']+=1
            opening,first=d['hour_o'][i,0,j],d['hour_c'][i,0,j]
            h=d['hh'][i-1,j]
            if not all(np.isfinite(v) and v>0 for v in (opening,first)):
                n['missing_bar']+=1
                continue
            if market is None or not pool[j] or not np.isfinite(h) or h<=0:
                n['missing_x']+=1
                continue
            a,_,change,age,previous=feed[i]
            x=(math.log(prices[-1,j]/prices[0,j]),math.log(first/opening),float(h),market,
               day.weekday(),day.day,float(age),float(previous),float(a))
            z=(float(change),)
            # Structural blank for an unobserved label. Never scored or trained on.
            query=c.Opportunity(ticker,x,z,stamp(day,11),stamp(day,0),stamp(day,0),stamp(day,11,1),
                                None,None,stamp(day,19),0.,.1,0.)
            result.append((i,j,first,query))
            n['queries']+=1
    return result,stats


def panel(d,base,dates,feed):
    requests,stats=queries(d,base,dates,feed)
    pending=[]
    unresolved=[]
    omit=set()
    prior={}
    for i,j,first,r in requests:
        day=r.day
        n=stats[r.symbol]
        entry=d['hour_o'][i,2,j]
        paid=np.isfinite(entry) and entry>0
        n['paid' if paid else 'missed']+=1
        prior[day,r.symbol]=100*math.log(entry/first) if paid else 0.
        settled=None
        if i+5>=len(dates) or (day.year<=2018<dates[i+5].year):
            n['edge' if i+5>=len(dates) else 'cross']+=1
            omit.add(day)
        else:
            end=dates[i+5]
            finish=d['hour_o'][i+5,2,j]
            if paid and not (np.isfinite(finish) and finish>0):
                n['censored']+=1
                unresolved.append((day.isoformat(),r.symbol))
                omit.add(day)
            else:
                settled=replace(r,known=stamp(end,19),fill=stamp(day,12) if paid else None,
                    exit=stamp(end,12) if paid else None,fee=.1 if paid else 0.,
                    gross=100*math.log(finish/entry) if paid else 0.)
        pending.append((r,settled))
    labels={}
    for r,settled in pending:
        if r.day in omit:
            stats[r.symbol]['excluded']+=1
            continue
        assert settled is not None
        labels[r.day,r.symbol]=settled
    counts=sum(stats.values(),Counter())
    counts.update(excluded_days=len(omit),censored_days=len(set(k for k,_ in unresolved)))
    return [r for r,_ in pending],labels,dict(counts),dict(stats),unresolved,prior


def examine(folder,dates,d,base,feeds):
    screens={}
    for label,feed,pubs in feeds:
        tests,labels,stats,by_name,unresolved,prior=panel(d,base,dates,feed)
        path=folder/(label+'.npz')
        scores=predictions8.measure(tests,labels,path,prior,dict(zip(dates,pubs)))
        screens[label]=dict(stats=stats,by_name=by_name,unresolved=unresolved,results=scores,sha=digest(path))
    return screens


def before(n,folder,view,dates,d,base):
    feed,pubs,coverage=projection(view,dates)
    evidence=dict(coverage=coverage,family=admit8.family(n))
    if n==350:
        late=np.vstack((np.zeros((1,5)),feed[:-1]))
        evidence['screens']=examine(folder,dates,d,base,[('normal',feed,pubs),('late',late,[None]+pubs[:-1])])
    ru=feed[:,:2].copy()
    ru.setflags(write=False)
    return dict(evidence=evidence,features=dict(ru=ru))
