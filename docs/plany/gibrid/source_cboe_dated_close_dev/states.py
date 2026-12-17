"""Conditional dated-replay states; no ingestion/first-print claim or fallback."""
from bisect import bisect_right
from datetime import date,datetime,time,timedelta
from zoneinfo import ZoneInfo
MOSCOW=ZoneInfo('Europe/Moscow')
CLOCK_KIND='CANONICAL_DATED_REPLAY_ASSUMPTION'


def contract_available_from(observed):
    return datetime.combine(observed+timedelta(days=1),time.max,MOSCOW)


def selected(rows,origin):
    cutoff=origin-timedelta(days=2)
    position=bisect_right(tuple(r.date for r in rows),cutoff)-1
    return rows[position] if position>=0 else None


def state(rows,origin):
    row=selected(rows,origin)
    if row is None:return dict(status='NO_CANONICAL_ROW',observation_date=None,age_days=None,eligible=False,value=None)
    return dict(status=row.status,observation_date=row.date.isoformat(),age_days=(origin-row.date).days,
        eligible=row.status=='POSITIVE_FINITE',value=row.value if row.status=='POSITIVE_FINITE' else None)


def pair(a,b,origin):
    left,right=state(a,origin),state(b,origin)
    if not(left['eligible'] and right['eligible']):status='PAIR_SOURCE_UNUSABLE'
    elif left['observation_date']!=right['observation_date']:status='PAIR_NOT_ALIGNED'
    else:status='PAIR_SAME_OBSERVATION'
    return dict(origin=origin.isoformat(),status=status,VIX={k:v for k,v in left.items() if k!='value'},
        VIX3M={k:v for k,v in right.items() if k!='value'})


def verify_prefix(rows,origin):
    from decimal import Decimal
    from .reader import CloseRow
    cutoff=origin-timedelta(days=2);baseline=selected(rows,origin)
    physical=tuple(r for r in rows if r.date<=cutoff)
    mutated=tuple(r if r.date<=cutoff else CloseRow(r.date,'POSITIVE_FINITE',Decimal('1'),'SYNTHETIC_FUTURE') for r in rows)
    assert selected(physical,origin)==baseline and selected(mutated,origin)==baseline
    if baseline is not None:
        known=contract_available_from(baseline.date)
        assert known.date()<origin and known<datetime.combine(origin,time.min,MOSCOW)
        assert known<datetime.combine(origin,time(9),MOSCOW)
    return True
