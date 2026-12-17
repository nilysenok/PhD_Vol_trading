"""Independent standing-window/status/domain fixtures, invented Decimal values."""
from datetime import date
from decimal import Decimal
from dataclasses import dataclass
from unittest.mock import patch
from ..source_cboe_dated_close_api import core as C,api as API,guard as G
@dataclass(frozen=True)
class Row:
    date:date
    status:str
    value:object
    raw_close_sha256:str='a'*64

def denied(fn):
    try:fn()
    except C.Stop:return
    raise AssertionError('unsafe API state accepted')

def check():
    version=(('VIX','b'*64),('VIX3M','c'*64));a=(Row(date(2014,2,1),'POSITIVE_FINITE',Decimal('10')),);b=(Row(date(2014,2,1),'POSITIVE_FINITE',Decimal('20')),)
    C.validate_rows(a);C.validate_rows(b)
    p=C.pair(a,b,date(2014,2,24),version);assert p.values==C.PairValues(Decimal('10'),Decimal('20'),date(2014,2,1))
    assert p.window_start==date(2014,2,1) and p.VIX.age_at_origin_days==23 and p.VIX.age_at_cutoff_days==21
    stale=C.pair(a,b,date(2014,2,25),version);assert stale.values is None and stale.VIX.source_status=='POSITIVE_FINITE' and stale.VIX.eligibility_reason=='OUTSIDE_LOGICAL_WINDOW'
    later=Row(date(2014,2,2),'POSITIVE_FINITE',Decimal('11'))
    assert C.pair(a+(later,),b,date(2014,2,5),version).status==C.PairStatus.UNALIGNED
    for status,value,kind in [('FINITE_NONPOSITIVE',Decimal(0),'ZERO'),('FINITE_NONPOSITIVE',Decimal(-1),'NEGATIVE'),('SOURCE_MISSING',None,None),('INVALID_NONFINITE',None,None),('INVALID_TOKEN',None,None)]:
        rows=a+(Row(date(2014,2,2),status,value),);C.validate_rows(rows);v=C.pair(rows,b,date(2014,2,5),version)
        assert v.values is None and v.VIX.observation_date==date(2014,2,2) and v.VIX.nonpositive_kind==kind and v.VIX.source_status==status
    early=C.pair((Row(date(2014,1,2),'POSITIVE_FINITE',Decimal(1)),),(Row(date(2014,1,2),'POSITIVE_FINITE',Decimal(2)),),date(2014,1,4),version)
    assert early.values is not None and early.window_coverage=='PARTIAL_REGISTERED_PREFIX'
    provider=API.Provider({'VIX':a,'VIX3M':b},version,object())
    with patch.object(G,'require',side_effect=AssertionError('scope before permission/source')):denied(lambda:provider.pair(date(2019,1,1)))
    future=Row(date(2014,3,1),'POSITIVE_FINITE',Decimal('999'))
    assert C.pair(a+(future,),b+(future,),date(2014,2,24),version)==p
    denied(lambda:C.PairValues(Decimal(1),Decimal(2),date(2014,2,1),'PHYSICAL_RV'))
    return dict(passed=True,standing_22_civil_dates=True,early_window_partial=True,no_positive_or_common_fallback=True,typed_nonpositive_preserved=True,future_scope_denied_before_source=True,actual_source_reads=0)
