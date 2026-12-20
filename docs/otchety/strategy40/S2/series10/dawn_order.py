"""Only after a completed morning observation. Never replace a failed order."""
from calendar import monthrange
from math import log,isfinite
import numpy as np
from book import Scenario
from series07.at_open import mixed
from series07.across import move
from .rules431 import source,announced,BANDS,enabled,normal
from .screen import opportunity


def obtain(p,views):
    assert set(views)=={'fomc'}
    days=p.calendar.date
    p.notice,p.band={},{}
    for lag in (0,1):
        p.band[lag],issued=announced(days,views['fomc'],lag)
        p.notice[lag]={t:issued[d] for d,t in zip(days,days[1:]) if d in issued}


def snapshot(p,d,j):
    t=d+1
    same=np.isfinite(p.close[d,j])&np.isfinite(p.market[d,:,3])
    ends=np.flatnonzero(same & (np.arange(54)>=44))
    stock,market=(p.close[d,j,ends[-1]],p.market[d,ends[-1],3]) if len(ends) else (np.nan,np.nan)
    a,b=p.open[t,j,1],p.market[t,1,0]
    x,y=p.close[t,j,1],p.market[t,1,3]
    fields=log(a/stock),log(b/market),log(x/a),log(y/b)
    return fields,stock,market


def morning(p,k,d,j,view):
    t=d+1
    (g,m,r,u),stock,market=view
    timely=(p.calendar[t]-p.calendar[d]).days<=7
    if k in 'ALUP':
        return 2,timely and round(r,10)<=-.0014
    if k in 'BMVQ':
        return 2,timely and round(m,10)>=0.
    if k in 'CNWRK':
        if not (timely and round(m,10)<0.):
            return 2,False
        for h in range(1,6):
            value=p.market[t,h,3]
            if not isfinite(value):
                return h+1,False
            if round(log(value/market),10)>=0.:
                return h+1,k=='K' or round(log(p.close[t,j,h]/stock),10)<=-.0014
        return 6,False
    assert k in 'FHJGIE'
    return (2 if k=='F' else 2+'HJGIE'.index(k)),timely


def early(p,key,i,j,opening,q,cfg):
    p.quick=8
    return p.entries[key][i,j]<=6


def choices(p,src,keys):
    p.early,p.execute=early,normal
    h={k:np.full(src.signal.shape,45) for k in keys}
    permit={k:src.signal.copy() for k in keys}
    shift={k:np.zeros_like(src.signal) for k in keys}
    p.dawn={}
    for i,j in zip(*np.where(src.signal)):
        snap=p.dawn[i,j]=snapshot(p,i,j)
        for k in keys:
            if enabled(p,k,i):
                shift[k][i,j]=True
                h[k][i,j],permit[k][i,j]=morning(p,k,i,j,snap)
    selected=move(p,src,h,shift,permit)
    # Reasons for morning cancellations. These fields cannot change any order.
    p.episode={k:np.zeros_like(src.signal,dtype=np.int8) for k in keys}
    for key in set('CK')&set(keys):
        for d,j in zip(*np.where(shift[key])):
            t=d+1
            r=int(h[key][d,j])-1
            (g,m,_,_),_,market=p.dawn[d,j]
            last=p.market[t,r,3]
            if (p.calendar[t]-p.calendar[d]).days>7:
                reason=8
            elif not isfinite(m):
                reason=2
            elif round(m,10)>=0.:
                reason=3
            elif not isfinite(last):
                reason=4
            elif round(log(last/market),10)<0.:
                assert r==5
                reason=6
            elif not isfinite(p.close[t,j,r]):
                reason=5
            else:
                reason=1 if selected[key].accept[t,j] else 7
            p.episode[key][t,j]=reason
    return selected


def prepare(p):
    src=source(p)
    candidates=choices(p,src,'F')
    book=mixed(p,candidates,Scenario(),[('F',)])['F']
    out={0:[],1:[]}
    for r in book:
        i,j=p.first+int(r['trigger_day']),int(r['j'])
        assert p.first+int(r['day'])==i+1
        d=p.calendar[i].date()
        vals=p.dawn[i,j][0]
        x=(src.shock[i,j],*(v if isfinite(v) else 0. for v in vals),*(float(not isfinite(v)) for v in vals),
           (p.calendar[i+1].date()-d).days,*(float(d.weekday()==w) for w in range(5)),
           float(d.day),float(d.month),float(monthrange(d.year,d.month)[1]-d.day<3))
        for lag in out:
            label=p.band[lag][i]
            out[lag].append(opportunity(p,r,(*x,float(label!='unknown')),(float(label in BANDS[1:3]),)))
    return book,out


def matched(p,x,regular,ref,wait):
    dates=x['trigger_day']
    band=p.band[0][p.first+dates]
    state=np.array([p.dawn[p.first+i,j][0][:2] for i,j in zip(dates,x['j'])])
    sign=np.round(state,10)<0
    eligible=np.isfinite(state).all(axis=1)
    result={k:[] for k in ['match_n','match_distinct','missing_gap','no_match','match_wait','match_t','neighbors']}
    for mask in [dates<p.split,dates>=p.split]:
        events=mask&np.isin(band,BANDS[1:3])
        ordinary=mask&(band=='weekday')&eligible
        result['missing_gap'].append(int((events&~eligible).sum()))
        pairs=[]
        for a in np.flatnonzero(events&eligible):
            ids=np.flatnonzero(ordinary&np.all(sign==sign[a],axis=1))
            if len(ids):
                b=ids[((state[ids]-state[a])**2).sum(axis=1).argmin()]
                pairs.append((int(a),int(b)))
        result['neighbors'].append([[int(dates[a]),int(dates[b])] for a,b in pairs])
        result['match_n'].append(len(pairs))
        result['match_distinct'].append(len({b for a,b in pairs}))
        result['no_match'].append(int((events&eligible).sum())-len(pairs))
        for k,book in [('match_wait',wait),('match_t',ref)]:
            v=regular['net']-book['net']
            result[k].append(sum(int(v[a])-int(v[b]) for a,b in pairs)/100)
    return result
