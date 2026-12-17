"""Pure ex-ante civil queries and the fixed annual schedule; no data imports."""
from datetime import date,datetime,time,timedelta
from zoneinfo import ZoneInfo
from hashlib import sha256
import json

H=(1,5,22)
MOSCOW=ZoneInfo('Europe/Moscow')


def domain(branch):
    if branch=='full':return date(2015,1,1),date(2025,12,31)
    if branch=='T2019':return date(2015,1,1),date(2019,12,31)
    raise ValueError('branch')


def calendar(branch,names,universe_sha256):
    """names/order must be bound to the independent registered universe manifest."""
    if not isinstance(names,tuple) or len(names)!=17 or len(set(names))!=17:
        raise ValueError('immutable registered universe17 required')
    actual=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    if actual!=universe_sha256:raise ValueError('universe manifest differs')
    start,end=domain(branch);day=start
    while day<=end:
        stamp=datetime.combine(day,time(9),MOSCOW)
        for name in names:
            for h in H:yield (branch,stamp,name,h)
        day+=timedelta(days=1)


def schedule(branch):
    last_warm,validation,last_outer=(2015,2016,2025) if branch=='full' else (2017,2018,2019)
    domain(branch)  # Reject unknown branches before producing a schedule.
    events=[]
    for year in range(2015,last_warm+1):
        for quarter in (1,2,3,4):
            events.append((date(year,3*quarter-2,1),f'{year}Q{quarter}','teacher'))
    events.append((date(validation,1,1),str(validation),'validation'))
    for year in range(validation+1,last_outer+1):
        events.append((date(year,1,1),str(year),'outer'))
    return tuple(events)


def native_origin_known(origin,name,cut,present_receipts):
    """Pure receipt metadata predicate, never absence inference or future lookup."""
    receipt=present_receipts.get((origin,name))
    if receipt is None:return False
    known_at,body_sha256=receipt
    if not isinstance(known_at,datetime) or known_at.tzinfo is None or len(body_sha256)!=64:
        raise ValueError('typed positive receipt clock/hash required')
    return known_at<cut
