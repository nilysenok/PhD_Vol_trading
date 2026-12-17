"""Pure typed latest-row pair; no retrieval, transforms, parameters or fallback."""
from dataclasses import dataclass
from datetime import date,datetime,timedelta
from decimal import Decimal
from bisect import bisect_right
from enum import Enum
START,END=date(2014,1,1),date(2018,12,31)
SPAN=21  # [D−21,D], difference21 days /22 possible civil dates, D=s−2.
from .guard import Stop
class PairStatus(str,Enum):
    USABLE='PAIR_SAME_OBSERVATION'
    UNUSABLE='PAIR_SOURCE_UNUSABLE'
    UNALIGNED='PAIR_NOT_ALIGNED'
@dataclass(frozen=True)
class SeriesState:
    source_status:str
    eligibility_reason:str
    observation_date:object
    age_at_origin_days:object
    age_at_cutoff_days:object
    eligible:bool
    raw_close_sha256:object
    nonpositive_kind:object=None
@dataclass(frozen=True)
class PairValues:
    VIX:Decimal
    VIX3M:Decimal
    observation_date:date
    units:str='CANONICAL_INDEX_LEVEL_AS_STORED'
    def __post_init__(self):
        if self.units!='CANONICAL_INDEX_LEVEL_AS_STORED' or any(not isinstance(v,Decimal) or not v.is_finite() or v<=0 for v in (self.VIX,self.VIX3M)):raise Stop('STOP_PAIR_VALUE_DOMAIN_OR_UNITS')
@dataclass(frozen=True)
class PairState:
    origin:date
    cutoff:date
    window_start:date
    window_coverage:str
    status:PairStatus
    VIX:SeriesState
    VIX3M:SeriesState
    values:object
    snapshot_versions:tuple
    clock_kind:str='CANONICAL_DATED_REPLAY_ASSUMPTION'
    first_print_certified:bool=False
    canonical_EOD_may_revise:bool=True

def require_origin(origin):
    if not isinstance(origin,date) or isinstance(origin,datetime) or not START<=origin<=END:raise Stop('STOP_CBOE_DEV_ORIGIN_SCOPE')
def validate_rows(rows):
    previous=None
    for row in rows:
        if not isinstance(row.date,date) or isinstance(row.date,datetime) or not START<=row.date<=END or (previous is not None and row.date<=previous):raise Stop('STOP_REGISTERED_ROW_GEOMETRY')
        previous=row.date
        if len(row.raw_close_sha256)!=64 or any(c not in 'abcdef0123456789' for c in row.raw_close_sha256):raise Stop('STOP_ROW_HASH')
        if row.status in ('POSITIVE_FINITE','FINITE_NONPOSITIVE'):
            if not isinstance(row.value,Decimal) or not row.value.is_finite():raise Stop('STOP_FINITE_ROW_PAYLOAD')
            if (row.status=='POSITIVE_FINITE')!=(row.value>0):raise Stop('STOP_ROW_DOMAIN_LABEL')
        elif row.status not in ('SOURCE_MISSING','INVALID_NONFINITE','INVALID_TOKEN') or row.value is not None:raise Stop('STOP_UNUSABLE_ROW_PAYLOAD')

def selected(rows,origin):
    j=bisect_right(tuple(r.date for r in rows),origin-timedelta(days=2))-1
    return rows[j] if j>=0 else None

def point(rows,origin):
    cutoff=origin-timedelta(days=2);row=selected(rows,origin)
    if row is None:return SeriesState('NO_CANONICAL_ROW','NO_ROW_IN_REGISTERED_PREFIX',None,None,None,False,None)
    sign=('ZERO' if row.value==0 else 'NEGATIVE') if row.status=='FINITE_NONPOSITIVE' else None
    eligible=row.status=='POSITIVE_FINITE' and row.date>=cutoff-timedelta(days=SPAN)
    reason='POSITIVE_IN_LOGICAL_WINDOW' if eligible else ('OUTSIDE_LOGICAL_WINDOW' if row.date<cutoff-timedelta(days=SPAN) else row.status)
    return SeriesState(row.status,reason,row.date,(origin-row.date).days,(cutoff-row.date).days,eligible,row.raw_close_sha256,sign)

def pair(vix,vix3m,origin,versions):
    require_origin(origin);left,right=point(vix,origin),point(vix3m,origin)
    status=PairStatus.UNUSABLE if not(left.eligible and right.eligible) else (PairStatus.USABLE if left.observation_date==right.observation_date else PairStatus.UNALIGNED)
    values=None
    if status==PairStatus.USABLE:values=PairValues(selected(vix,origin).value,selected(vix3m,origin).value,left.observation_date)
    cut=origin-timedelta(days=2);start=cut-timedelta(days=SPAN)
    return PairState(origin,cut,start,'FULL_REGISTERED_WINDOW' if start>=START else 'PARTIAL_REGISTERED_PREFIX',status,left,right,values,tuple(versions))
