"""Second conditional calendar and decision implementation, one instrument at a time."""
from datetime import datetime, time, timedelta
from fractions import Fraction

from peer05_engine import DAY_BOOKS, first_local, first_pivot, market_snapshot
from r05_adapter import PAPERS
from conditional.schedule05 import Decision


def start(day,n):
    return datetime.combine(day,time(10)) + (n-1)*timedelta(minutes=10)


def independent(records,day,lag):
    if day.weekday()>4 or lag not in (2,3):
        raise ValueError('schedule')
    previous = day-timedelta(days=3 if day.weekday()==0 else 1)
    planned,actual = {},{}
    for date in (previous,day):
        planned.update({start(date,n):(date,n) for n in range(1,55)})
    last = {}
    for bar in sorted(records,key=lambda b:b.time):
        if bar.ticker in last and bar.time-last[bar.ticker]<timedelta(minutes=10):
            raise ValueError('overlap')
        last[bar.ticker] = bar.time
        if bar.time not in planned:
            continue
        d,k = planned[bar.time]
        if d==day and k>10:
            continue
        actual[d,bar.ticker,k] = dict(high=bar.high,low=bar.low,close=bar.close,
                                      available=start(d,k+1))
    context = {}
    for ticker in PAPERS:
        history = [actual.get((previous,ticker,k)) for k in range(1,55)]
        if all(history):
            low = min(item['low'] for item in history)
            last_close = history[53]['close']
            context[day,ticker] = ((max(item['high'] for item in history)+low+last_close)/3,
                                   low,last_close)
    results = {}
    for p in PAPERS[::-1]:
        observations = [actual.get((day,p,k)) for k in range(1,11)]
        def record(key,t,k,status='ELIGIBLE',crossing=0):
            order = k+lag if status=='ELIGIBLE' else 0
            status = 'SALE_DEADLINE' if order>12 else status
            results[p,key] = Decision(status,t,k,order,crossing,t==4 and key=='C')
        trial,_ = first_pivot(observations,context.get((day,p)))
        if trial:
            t,_,_,failed = trial
            record('BP',t,t)
            record('B',t,t,'ELIGIBLE' if failed else 'NO_FAILURE')
        elif (day,p) not in context:
            results[p,'BP'] = results[p,'B'] = Decision('MISSING_PREVIOUS')
        breach,_ = first_local(observations)
        if breach:
            t,ts,bound = breach
            record('AI',t,t)
            if t==10 or not observations[t]:
                results[p,'AD'] = results[p,'A'] = Decision('EDGE' if t==10 else 'MISSING_CONFIRMATION',t)
            else:
                record('AD',t,t+1)
                record('A',t,t+1,'ELIGIBLE' if observations[t]['low']>bound else 'NO_HOLD')
            seen = market_snapshot(day,p,t,ts,PAPERS,actual,context)
            if seen is None:
                for key in ('CM','CQ','C'):
                    record(key,t,t,'MISSING_MARKET')
            else:
                current,threshold,label = seen
                peers = [q for q in PAPERS if q!=p]
                def above(n):
                    value = sum((actual[day,q,n]['close']/context[day,q][2] for q in peers),
                                Fraction(0))
                    return value>16*threshold
                m = next((n for n in range(4,t+1) if above(n)),0)
                record('CM',t,t,crossing=m)
                record('CQ',t,t,'ELIGIBLE' if current>threshold else 'NO_CURRENT',m)
                status = {'EARLIER':'ELIGIBLE','SIMULTANEOUS':'SIMULTANEOUS','NO_MARKET_BREAK':'NO_CURRENT'}
                record('C',t,t,status[label],m)
        for key in DAY_BOOKS:
            if (p,key) not in results:
                results[p,key] = Decision('NO_EVENT' if all(observations) else 'MISSING_PREFIX')
    return results


def execution(records,paper,day,d):
    if d.status!='ELIGIBLE':
        return d.status,None,None
    wanted = start(day,d.target)
    entry,limit = None,start(day,13)
    for bar in sorted(records,key=lambda r:r.time):
        if bar.ticker!=paper or bar.time<wanted:
            continue
        if entry is None:
            if bar.time>wanted:
                break
            if bar.forbidden:
                return 'BAN',None,None
            entry = bar.time
        if bar.time>=limit:
            status = 'CLOSED'
            if bar.time>limit:
                status = 'FORCED_OVERNIGHT' if bar.time.date()>day else 'LATE_EXIT'
            return status,entry,bar.time
    return ('CENSORED',entry,None) if entry else ('EXPIRED',None,None)
