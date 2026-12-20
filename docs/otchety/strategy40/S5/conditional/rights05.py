"""One fixed-notional slot. Market orders from this conditional exercise only."""
from dataclasses import dataclass, replace
from datetime import datetime, time, timedelta
from typing import Optional

from conditional.schedule05 import address, BAR
from r05_adapter import require


@dataclass(frozen=True)
class Request:
    night: bool
    known: datetime
    target: datetime
    expires: datetime
    due: datetime


@dataclass(frozen=True)
class Action:
    reason: str
    entry: Optional[datetime] = None
    exit: Optional[datetime] = None


def daytime(day,decision):
    require(decision.status=='ELIGIBLE' and 4<=decision.k<=10
            and decision.target-decision.k in (2,3) and decision.target<13, 'day order')
    start = address(day,decision.target)
    return Request(False,address(day,decision.k)+BAR,start,start,address(day,13))


def evening(day):
    tomorrow = day+timedelta(days=1)
    while tomorrow.weekday()>4:
        tomorrow += timedelta(days=1)
    return Request(True,datetime.combine(day,time(17,50)),datetime.combine(day,time(18,20)),
                   datetime.combine(day,time(19)),datetime.combine(tomorrow,time(10,30)))


def play(own, orders, horizon):
    """Synchronous event loop. No calls to the independent interval resolver."""
    timeline = set(own)
    intent = {}
    for q in orders:
        require(q.known<=horizon and q.known<q.target<=q.expires<q.due and
                (q.night or q.expires==q.target),'unreachable intent')
        bucket = intent.setdefault(q.known,{})
        require(q.night not in bucket,'duplicate')
        bucket[q.night] = q
        timeline.update([q.known,q.expires])
    reserved = held = last_night_sale = None
    spent,results = set(),{}
    for t in sorted(timeline):
        if t>horizon:
            break
        for night in (True,False):
            q = intent.get(t,{}).get(night)
            if q is None:
                continue
            key = t.date(),night
            if key in spent:
                results[q] = Action('SPENT')
            elif reserved is not None:
                results[q] = Action('RESERVED')
            elif held is not None:
                results[q] = Action('OCCUPIED')
            elif night and last_night_sale==t.date():
                results[q] = Action('NIGHT_LOCK')
            else:
                spent.add(key)
                reserved = q
                results[q] = Action('PENDING')
        bar = own.get(t)
        if held is not None and bar and t>=held.due:
            reason = 'CLOSED' if t==held.due else 'LATE_EXIT'
            if not held.night and t.date()!=held.known.date():
                reason = 'FORCED_OVERNIGHT'
            results[held] = replace(results[held],reason=reason,exit=t)
            if held.night:
                last_night_sale = t.date()
            held = None
        if reserved and t>=reserved.target:
            if bar and (not reserved.night or t<reserved.expires):
                if bar.forbidden:
                    results[reserved] = Action('BAN')
                else:
                    held = reserved
                    results[held] = Action('CENSORED',t)
                reserved = None
            elif t>=reserved.expires:
                results[reserved] = Action('EXPIRED')
                reserved = None
    return results
