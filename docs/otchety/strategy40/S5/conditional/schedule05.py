"""Intraday decisions for the conditional, fixed 54-slot experiment. No file access."""
from dataclasses import dataclass
from datetime import datetime, timedelta
from fractions import Fraction as Q

from peer05_engine import DAY_BOOKS
from r05_adapter import PAPERS, require

BAR = timedelta(minutes=10)
ONE = timedelta(days=1)


@dataclass(frozen=True)
class Bar:
    ticker: str
    time: datetime
    open: Q
    high: Q
    low: Q
    close: Q
    volume: Q
    forbidden: bool = False


def normalize(ticker,time,op,hi,lo,cl,vol,*,tick,price_factor,forbidden=False):
    """The provider must supply known unit facts before this step."""
    o,h,l,c,v,tick,factor = [Q(str(x)) for x in (op,hi,lo,cl,vol,tick,price_factor)]
    require(ticker in PAPERS and time.tzinfo is None and v>=0 and factor>0 and tick>0 and
            0<l<=min(o,c)<=max(o,c)<=h and all(x%tick==0 for x in (o,h,l,c)),
            'unit, timestamp or price')
    return Bar(ticker,time,o*factor,h*factor,l*factor,c*factor,v/factor,forbidden)


def address(day,k):
    require(1<=k<=54,'outside plan')
    return datetime.combine(day,datetime.min.time())+timedelta(minutes=590+10*k)


def index(bars):
    keyed = {p:{} for p in PAPERS}
    for b in bars:
        own = keyed[b.ticker]
        require(b.time not in own,'duplicate')
        own[b.time] = b
    for series in keyed.values():
        times = sorted(series)
        require(all(a+BAR<=b for a,b in zip(times,times[1:])),'overlap')
    return keyed


@dataclass(frozen=True)
class Decision:
    status: str
    probe: int = 0
    k: int = 0
    target: int = 0
    first_market: int = 0
    structural: bool = False


def prior(day):
    y = day-ONE
    while y.weekday()>4:
        y -= ONE
    return y


def signal(tape,day,lag=2):
    """Scan all instruments together, with earlier peer confirmation from an exact basket."""
    require(lag in (2,3) and day.weekday()<5,'schedule')
    hist,local,levels = {},{},{}
    out = {}
    for p in PAPERS:
        old = [tape[p].get(address(prior(day),slot)) for slot in range(1,55)]
        if all(old):
            h,l,c = max(x.high for x in old),min(x.low for x in old),old[-1].close
            hist[p] = ((h+l+c)/3,l,c)
        local[p],levels[p] = [],[]
    first, failure, broken, market_broken = {},set(),set(),set()
    for i in range(1,11):
        now = address(day,i)
        observed = {p:tape[p].get(now) for p in PAPERS}
        ratios = {p:observed[p].close/hist[p][2] for p in PAPERS if p in hist and observed[p]}
        total = sum(ratios.values())
        for p in PAPERS:
            if len(ratios)-int(p in ratios)!=16:
                market_broken.add(p)
            if p not in market_broken:
                levels[p].append((total-ratios.get(p,0))/16)
            if not observed[p]:
                broken.add(p)
            if p in broken:
                continue
            row = observed[p]
            bars = local[p]
            bars.append(row)
            def decide(book,allowed=True,why='',probe=i,m=0):
                result = 'ELIGIBLE' if allowed else why
                slot = i+lag if allowed else 0
                if allowed and slot>=13:
                    result = 'SALE_DEADLINE'
                out[p,book] = Decision(result,probe,i,slot,m,book=='C' and probe==4)
            if i>=4:
                if p in hist and (p,'BP') not in out:
                    pivot = hist[p][0]
                    if bars[-2].close<=pivot<row.close:
                        decide('BP')
                        decide('B',p in failure,'NO_FAILURE')
                bound = max(b.high for b in bars[:3])
                if p not in first and row.close>bound:
                    first[p] = i
                    decide('AI')
                    if p in market_broken:
                        for k in ('CM','CQ','C'):
                            decide(k,False,'MISSING_MARKET')
                    else:
                        m = levels[p]
                        ceiling = max(m[:3])
                        crossing = next((j+1 for j in range(3,i) if m[j]>ceiling),0)
                        current = m[-1]>ceiling
                        decide('CM',m=crossing)
                        decide('CQ',current,'NO_CURRENT',m=crossing)
                        decide('C',current and crossing<i,'SIMULTANEOUS' if current else 'NO_CURRENT',
                               m=crossing)
                if first.get(p)==i-1:
                    decide('AD',probe=i-1)
                    decide('A',row.low>bound,'NO_HOLD',probe=i-1)
            if p in hist and row.close<hist[p][1]:
                failure.add(p)
    for p in PAPERS:
        for book in DAY_BOOKS:
            if (p,book) in out:
                continue
            if book in ('A','AD') and p in first:
                t = first[p]
                out[p,book] = Decision('EDGE' if t==10 else 'MISSING_CONFIRMATION',t)
            elif book in ('B','BP') and p not in hist:
                out[p,book] = Decision('MISSING_PREVIOUS')
            else:
                out[p,book] = Decision('MISSING_PREFIX' if p in broken else 'NO_EVENT')
    return out


def settle(own,day,decision):
    """A single accepted daily right. Inspect expiry and sale independently of current-day length."""
    if decision.status!='ELIGIBLE':
        return (decision.status,None,None)
    target = address(day,decision.target)
    if target not in own:
        return 'EXPIRED',None,None
    if own[target].forbidden:
        return 'BAN',None,None
    due = address(day,13)
    close = min((t for t in own if t>=due), default=None)
    status = ('CENSORED' if close is None else 'FORCED_OVERNIGHT' if close.date()!=day
              else 'LATE_EXIT' if close!=due else 'CLOSED')
    return status,target,close
