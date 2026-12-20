"""Previous mornings, effective dates of observations, and one update per release package."""
from collections import Counter
from dataclasses import replace
from datetime import date
from unittest.mock import patch
import numpy as np
from curve_admit8 import clock,ROLES
import screen8

CHANGE=date(2021,2,15)
basic=screen8.queries


def sign(v):
    return int(v>0)-int(v<0)


def assemble(view,dates,scope,length=2):
    strict=scope!='normal'
    assert scope in ('normal','strict','clean') and length in (2,3)
    latest=()
    valid={}
    totals=Counter()
    for i,day in enumerate(dates):
        if day<date(2015,1,1):
            continue
        rows=view(day,strict=strict)
        assert rows[:len(latest)]==latest
        changes=len(rows)-len(latest)
        group='first_' if day.year<=2018 else 'second_'
        if not changes:
            totals[group+('repeat' if rows else 'missing')]+=1
            continue
        latest=rows
        totals[group+'packages']+=1
        totals[group+'rows']+=changes
        totals[group+'multiple']+=int(changes>1)
        if len(rows)<length:
            totals[group+'short']+=1
            continue
        window=rows[-length:]
        steps=[x[0] for x in window]
        assert steps[0]>=(clock.CHANGE if strict else clock.FIRST)
        assert (day-steps[-1]).days>=2 and all(u<v for u,v in zip(steps,steps[1:]))
        if (day-steps[-1]).days>14 or any((v-u).days>10 for u,v in zip(steps,steps[1:])):
            totals[group+'old']+=1
            continue
        if scope=='clean' and steps[0]<CHANGE<=steps[-1]:
            totals[group+'revision']+=1
            continue
        valid[i]=window
        totals[group+'known']+=1
    return valid,dict(totals)


def slope(view,dates,scope):
    valid,stats=assemble(view,dates,scope)
    feed=np.zeros((len(dates),8))
    pubs=[None]*len(dates)
    for i,((_,a,_,c),(t,x,_,z)) in valid.items():
        da=x-a
        dc=z-c
        change=dc-da
        feed[i]=(1,sign(da),float(change),(dates[i]-t).days,float(x),float(da),sign(change),sign(dc))
        pubs[i]=t
    return feed,pubs,stats


def queries(d,base,dates,feed):
    original,counts=basic(d,base,dates,feed[:,:5])
    result=[]
    for i,j,price,r in original:
        x=(*r.x[:-1],float(feed[i,5]),r.x[-1])
        result.append((i,j,price,replace(r,x=x)))
    return result,counts


def deliver(view,dates,builder):
    feeds=[]
    stats={}
    for role,lagged in zip(ROLES[::2],ROLES[1::2]):
        feed,pubs,coverage=builder(view,dates,role)
        stats[role]=coverage
        assert np.isin(feed[:,0],(0,1)).all() and not feed[feed[:,0]==0].any()
        assert all((t is not None)==bool(f) for t,f in zip(pubs,feed[:,0]))
        late=np.vstack((np.zeros_like(feed[:1]),feed[:-1]))
        feeds.extend([(role,feed,pubs),(lagged,late,[None]+pubs[:-1])])
    primary,strict,clean=[f for _,f,_ in feeds[::2]]
    for x,y in [(strict,primary),(clean,strict)]:
        np.testing.assert_array_equal(x[x[:,0]==1],y[x[:,0]==1])
    omitted=np.flatnonzero(strict[:,0]>clean[:,0])
    assert len(omitted)==stats['clean'].get('second_revision',0)
    stats['revision_days']=[str(dates[i]) for i in omitted]
    return feeds,stats


def before(n,folder,view,dates,d,base):
    assert n in (356,357)
    if n==356:
        feeds,coverage=deliver(view,dates,slope)
        with patch.object(screen8,'queries',queries):
            scores=screen8.examine(folder,dates,d,base,feeds)
        evidence=dict(family='curve',coverage=coverage,screens=scores)
        feed=feeds[0][1]
    else:
        feed,_,coverage=slope(view,dates,'normal')
        evidence=dict(family='curve',coverage=coverage)
    facts=feed[:,[0,1,6,7]].copy()
    facts.setflags(write=False)
    return dict(features=dict(bond=facts),evidence=evidence)
