"""Second implementation. Recover common close, date pairs and the first actionable slot."""
from datetime import timedelta
from math import log,isfinite
import numpy as np
from .verify431 import hour,rank


def reconstruct(p,views):
    assert list(views)==['fomc']
    p.labels,p.notice={},{}
    for lag in (0,1):
        p.notice[lag]=messages={}
        for i,d in enumerate(p.calendar.date):
            label='unknown'
            if i>=lag:
                clock=p.calendar[i-lag].date()
                if clock.year>=2015:
                    annual=[r for r in views['fomc'](clock) if r[2].year==d.year]
                    if annual:
                        assert len(annual)==8 and all((clock-a).days>1 and (r-l).days==1 for a,l,r in annual)
                        pub,={a for a,_,_ in annual}
                        if i+1<len(p.calendar):
                            messages[p.calendar[i+1].date()]=pub.toordinal()
                        if d in {r for _,_,r in annual}:
                            label='end'+str(hour(d))
                        else:
                            label='weekday' if d.isoweekday() in (3,4) else 'other'
            p.labels[i,lag]=label


def inputs(p,d,j):
    t=d+1
    for k in range(53,43,-1):
        x,y=p.close[d,j,k],p.market[d,k,3]
        if isfinite(x) and isfinite(y):
            break
    else:
        x=y=float('nan')
    a,b=p.open[t,j,1],p.market[t,1,0]
    return (log(a/x),log(b/y),log(p.close[t,j,1]/a),log(p.market[t,1,3]/b)),x,y


def features(p,i,j,h,lag):
    assert h==2
    d=p.calendar[i-1].date()
    raw,_,_=inputs(p,i-1,j)
    us=p.labels[i-1,lag]
    old=(p.raw[1][1][i-1,j],*(v if isfinite(v) else 0. for v in raw),
         *(not isfinite(v) for v in raw),(p.calendar[i].date()-d).days,
         *(d.isoweekday()==k for k in range(1,6)),d.day,d.month,(d+timedelta(days=3)).month!=d.month,us!='unknown')
    return old,(us in ('end21','end22'),)


def assign(p,k,i,j):
    if k=='T' or (k not in 'UVWF' and not (p.calendar[i].isoweekday() in (3,4) if k in 'PQR' else
                         p.labels[i,int(k in 'LMN')].startswith('end'))):
        return i,45,True
    t=i+1
    (g,m,r,u),x,y=inputs(p,i,j)
    valid=p.calendar[t]<=p.calendar[i]+timedelta(days=7)
    if k in ('A','L','U','P'):
        return t,2,valid and round(r,10)<=-.0014
    if k in ('B','M','V','Q'):
        return t,2,valid and round(m,10)>=0.
    fixed=dict(H=2,J=3,G=4,I=5,E=6,F=2)
    if k in fixed:
        return t,fixed[k],valid
    assert k in 'CNWRK'
    if not valid or not isfinite(m) or round(m,10)>=0.:
        return t,2,False
    closes=p.market[t,1:6,3]
    idx=next((slot for slot,v in enumerate(closes,1) if not isfinite(v) or round(log(v/y),10)>=0.),0)
    if idx==0:
        return t,6,False
    if not isfinite(closes[idx-1]):
        return t,idx+1,False
    return t,idx+1,k=='K' or round(log(p.close[t,j,idx]/x),10)<=-.0014


def why(p,i,j,k):
    t=i+1
    if (p.calendar[t]-p.calendar[i]).days>=8:
        return 8
    (_,m,_,_),x,y=inputs(p,i,j)
    if not isfinite(m):
        return 2
    if round(m,10)>=0.:
        return 3
    for h in range(1,6):
        w=p.market[t,h,3]
        if not isfinite(w):
            return 4
        if round(log(w/y),10)>=0.:
            a=p.close[t,j,h]
            if not isfinite(a):
                return 5
            return 7 if k=='C' and round(log(a/x),10)>-.0014 else 1
    return 6


def pairs(p,key,b,v):
    groups,spreads={},{}
    for k,r in enumerate(b['T']):
        d=int(r['day'])
        i=d+p.first
        groups[d]=k
        (a,m,_,_),x,y=inputs(p,i,r['j'])
        if isfinite(a+m):
            spreads[d]=(a,m)
    for side in range(2):
        test=[d for d in groups if (d>=p.split)==side and p.labels[p.first+d,0].startswith('end')]
        ref=[d for d in spreads if (d>=p.split)==side and p.labels[p.first+d,0]=='weekday']
        which=[]
        for d in test:
            if d not in spreads:
                continue
            def tag(e):
                return tuple(round(z,10)>=0. for z in spreads[e])
            def distance(e):
                return sum((x-y)*(x-y) for x,y in zip(spreads[d],spreads[e]))
            eligible=[(distance(e),e) for e in ref if tag(e)==tag(d)]
            if eligible:
                which.append([d,min(eligible)[1]])
        assert v['neighbors'][side]==which and v['match_n'][side]==len(which)
        assert v['match_distinct'][side]==len(set(c for d,c in which))
        absent=sum(d not in spreads for d in test)
        assert v['missing_gap'][side]==absent and v['no_match'][side]==len(test)-absent-len(which)
        for field,neutral in [('match_wait','F'),('match_t','T')]:
            active={'A':'U','B':'V','C':'W'}[key]
            def diff(d):
                k=groups[d]
                return int(b[active][k]['net'])-int(b[neutral][k]['net'])
            assert sum(diff(d)-diff(c) for d,c in which)/100==v[field][side]
