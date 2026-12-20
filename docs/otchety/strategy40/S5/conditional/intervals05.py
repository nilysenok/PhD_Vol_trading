"""Solve one ticker by ordered half-open windows and inclusive release times."""
from bisect import bisect_left
from datetime import timedelta, datetime, time

from conditional.rights05 import Request, Action
from conditional.independent05 import start


def request(d,day_signal=None):
    if day_signal is None:
        midnight = datetime.combine(d,time())
        next_ = midnight+timedelta(days=(3 if d.weekday()==4 else 2 if d.weekday()==5 else 1))
        return Request(True,midnight+timedelta(minutes=1070),midnight+timedelta(minutes=1100),
                       midnight+timedelta(minutes=1140),next_+timedelta(minutes=630))
    if day_signal.status!='ELIGIBLE':
        raise ValueError('rejected decision')
    t = start(d,day_signal.target)
    return Request(False,start(d,day_signal.k+1),t,t,start(d,13))


def resolve(own,orders,horizon):
    times = sorted(x for x in own if x<=horizon)
    rights = set()
    resolved = {}
    until = pending = datetime.min
    last = None
    seen = set()
    for q in sorted(orders,key=lambda r:(r.known,not r.night)):
        if (q.night,q.known) in seen or q.known>horizon or not (q.known<q.target<=q.expires<q.due):
            raise ValueError('intent')
        seen.add((q.night,q.known))
        key = q.night,q.known.date()
        error = ('SPENT' if key in rights else 'RESERVED' if q.known<=pending else
                 'OCCUPIED' if q.known<=until else 'NIGHT_LOCK' if q.night and key[1]==last else '')
        if error:
            resolved[q] = Action(error)
            continue
        rights.add(key)
        j = bisect_left(times,q.target)
        if j==len(times) or (times[j]>=q.expires if q.night else times[j]!=q.target):
            pending = q.expires
            resolved[q] = Action('EXPIRED' if pending<=horizon else 'PENDING')
            continue
        pending = times[j]
        if own[pending].forbidden:
            resolved[q] = Action('BAN')
            continue
        k = bisect_left(times,q.due)
        if k==len(times):
            until = datetime.max
            resolved[q] = Action('CENSORED',pending)
            continue
        until = times[k]
        if q.night:
            last = until.date()
        why = ('FORCED_OVERNIGHT' if not q.night and until.date()>q.known.date() else
               'LATE_EXIT' if until>q.due else 'CLOSED')
        resolved[q] = Action(why,pending,until)
    return resolved
