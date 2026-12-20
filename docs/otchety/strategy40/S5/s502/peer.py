"""S5-02 role two. One independent stock scan, cross products, set comparisons and reverse search."""
from bisect import bisect_left
from datetime import timedelta
from fractions import Fraction as Q
import math
import sys

from conditional.schedule05 import Decision
from r05_adapter import PAPERS, require
from s502.schema import DAY, Snapshot, Result, PRICE_ACTION, valid_inputs


def band(a,b):
    if a==b:
        return 0
    bounds = [b*z for z in [25,50,100]]
    m = bisect_left(bounds,abs(a-b)*10_000)+1
    return m if a>b else -m


def reachable(u,bound,factor):
    """Does the real interval contain a representable monetary quote on either side?"""
    ceiling = Q(repr(sys.float_info.max))/factor
    hit = max(bound,u)<ceiling
    if bound<=u:
        return False,hit
    if bound>=ceiling:
        return u<ceiling,False
    # Round down only when the nearest float's decimal image exceeds the boundary.
    raw = float(bound*factor)
    if Q(repr(raw))>bound*factor:
        raw = math.nextafter(raw,0.)
    floor = Q(repr(raw))/factor
    successor = math.nextafter(raw,math.inf)
    require(floor<=bound and (math.isinf(successor) or Q(repr(successor))>bound*factor),
            'decimal floor')
    return floor>u,hit


def scan(bars,day,market,lag=2):
    earlier=day-timedelta(days=3 if day.weekday()==0 else 1)
    history=market.get(earlier,{})
    today=market.get(day,{})
    valid_inputs(bars,day,(history,today),lag)
    old=sorted(history)
    info=dict(previous_n=len(old),previous_first=old[0] if old else 0,
              previous_last=old[-1] if old else 0,previous_flat=len(set(history.values()))==1)
    rows={s:{} for s in PAPERS}
    for b in bars:
        key=6*(b.time.hour-10)+1+b.time.minute//10
        if key<=10:
            rows[b.ticker][key]=b
    answers={}
    for p in reversed(PAPERS):
        own=rows[p]
        limit=next((k for k in range(1,11) if k not in own),11)
        u=max((own[k].high for k in range(1,min(4,limit))),default=0)
        t=next((k for k in range(4,limit) if own[k].close>u),0)
        if not t:
            empty=Decision('NO_EVENT' if limit==11 else 'MISSING_PREFIX')
            answers[p]=Result(Snapshot(0,**info),dict.fromkeys(DAY,empty))
            continue
        def allow(what,why=None):
            state = (Decision(why,t,t) if why else
                     Decision('SALE_DEADLINE' if t+lag>=13 else 'ELIGIBLE',t,t,t+lag))
            for name in what.split():
                outcome[name]=state
        outcome={}
        allow('P')
        close=own[t].close
        needed=set(range(1,t+1))
        missing=len(needed-set(today))
        features=dict(**info,t=t,depth=band(close,u),missing_index=missing)
        excluded=list(PAPERS)
        excluded.remove(p)
        checks={1,t-1,t}
        absent=sum(len(checks-set(rows[q])) for q in excluded)
        features['missing_votes']=absent
        if not absent:
            dark=[]
            for j in (t-1,t):
                dark.append({q for q in excluded if rows[q][j].close<rows[q][1].close})
            prev,now=dark
            def mask(s):
                return int(''.join('1' if q in s else '0' for q in reversed(excluded)),2)
            features.update(before=mask(prev),now=mask(now),common=len(prev&now),
                            joined=len(now-prev),left=len(prev-now),
                            width=1 if len(now)>=13 else 0 if len(now)>=9 else -1)
        if missing:
            allow('AQ A BK BU B CK CW C','MISSING_INDEX')
        else:
            features['phase']=band(today[t],today[1])
            i=1
            for j in (2,3):
                if own[j].close*today[i]>own[i].close*today[j]:
                    i=j
            width=own[i].close*today[t]
            floor=width/today[i]
            factor=100 if p=='IRAO' and day>=PRICE_ACTION else 1
            no,yes=reachable(u,floor,factor)
            automatic=width<=u*today[i]
            features.update(automatic=automatic,can_fail=no,can_pass=yes)
            if own[t-1].close*today[i]>own[i].close*today[t-1]:
                allow('AQ A','ALREADY_ABOVE')
            else:
                allow('AQ')
                allow('A',None if close*today[i]>width else 'NO_RELATIVE')
            a=outcome['A']
            outcome['A']=Decision(a.status,a.probe,a.k,a.target,0,automatic)
            values=sorted(set(history.values()))
            if len(values)<2:
                allow('BK BU B','NO_RANGE')
            else:
                allow('BK')
                bottom,top=values[0],values[-1]
                j=t
                while j and 2*today[j]>top+bottom:
                    j-=1
                features.update(last_low=j,upper_position=int(today[t]>top))
                if j+1>=t:
                    allow('BU B','NOT_UPPER')
                else:
                    allow('BU')
                    if not j:
                        allow('B','ALWAYS_HIGH')
                    else:
                        allow('B','BELOW_RANGE' if today[j]<bottom else None)
            if absent:
                allow('CK CW C','MISSING_BASKET')
            else:
                allow('CK')
                if 2*len(now)<=len(excluded):
                    allow('CW C','NOT_WEAK')
                else:
                    allow('CW')
                    allow('C','NEW_WEAK' if 2*len(prev)<=len(excluded) else None)
        answers[p]=Result(Snapshot(**features),outcome)
    return answers
