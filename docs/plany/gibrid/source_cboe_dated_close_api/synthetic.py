"""Pure toy pair/window/unit/isolation checks; no actual CLOSE bodies opened."""
from dataclasses import dataclass,replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
import json,socket
from . import guard as G
from .core import pair,validate_rows,PairStatus,PairValues,Stop
from .api import load
@dataclass(frozen=True)
class ToyRow:
    date:date
    status:str
    value:object
    raw_close_sha256:str='a'*64
VERSIONS=(('VIX','b'*64),('VIX3M','c'*64))
def row(day,value='10',status='POSITIVE_FINITE'):
    return ToyRow(date.fromisoformat(day),status,Decimal(value) if value is not None else None)
def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('required source API rejection absent')
def main():
    old=socket.socket.connect
    def no_socket(*a,**k):raise AssertionError('no HTTP')
    socket.socket.connect=no_socket
    try:
        left=(row('2014-01-02','10.00'),row('2014-01-03','11'),row('2014-01-06','12'))
        right=(row('2014-01-02','90.000'),row('2014-01-03','91'),row('2014-01-06','92'))
        validate_rows(left);validate_rows(right);origin=date(2014,1,5)
        point=pair(left,right,origin,VERSIONS)
        assert point.status==PairStatus.USABLE and point.values==PairValues(Decimal('11'),Decimal('91'),date(2014,1,3))
        assert point.window_coverage=='PARTIAL_REGISTERED_PREFIX' and not point.first_print_certified and point.canonical_EOD_may_revise
        assert point.VIX.age_at_origin_days==2 and point.VIX.age_at_cutoff_days==0
        assert point.values.units=='CANONICAL_INDEX_LEVEL_AS_STORED'
        # Physical prefix/future perturbation leave the exact source packet unchanged.
        past_left=left[:2];past_right=right[:2]
        assert pair(past_left,past_right,origin,VERSIONS)==point
        changed=left[:2]+(replace(left[2],value=Decimal('999')),)
        assert pair(changed,right,origin,VERSIONS)==point
        for status,value,kind in [('FINITE_NONPOSITIVE','0','ZERO'),('FINITE_NONPOSITIVE','-3','NEGATIVE'),
            ('SOURCE_MISSING',None,None),('INVALID_NONFINITE',None,None),('INVALID_TOKEN',None,None)]:
            broken=left[:1]+(row('2014-01-03',value,status),)
            validate_rows(broken);p=pair(broken,right,origin,VERSIONS)
            assert p.status==PairStatus.UNUSABLE and p.values is None and p.VIX.source_status==status and p.VIX.nonpositive_kind==kind
            assert p.VIX.observation_date==date(2014,1,3)  # no older-positive fallback
        p=pair(left,right[:1],origin,VERSIONS)
        assert p.status==PairStatus.UNALIGNED and p.values is None  # no older-common fallback
        assert pair(left,right,date(2014,1,1),VERSIONS).values is None
        # Standing span21 /22 civil dates includes its exact left boundary.
        a=(row('2014-02-01'),);b=(row('2014-02-01','90'),)
        assert pair(a,b,date(2014,2,24),VERSIONS).status==PairStatus.USABLE
        stale=pair(a,b,date(2014,2,25),VERSIONS)
        assert stale.status==PairStatus.UNUSABLE and stale.VIX.eligibility_reason=='OUTSIDE_LOGICAL_WINDOW'
        assert stale.VIX.source_status=='POSITIVE_FINITE' and stale.VIX.observation_date==date(2014,2,1)
        for origin_bad in (date(2013,12,31),date(2019,1,1),date(2025,1,1)):denied(lambda:pair(left,right,origin_bad,VERSIONS))
        denied(lambda:PairValues(Decimal('0'),Decimal('1'),date(2014,1,3)))
        denied(lambda:PairValues(Decimal('1'),Decimal('1'),date(2014,1,3),'VARIANCE_OR_RV'))
        denied(lambda:validate_rows((row('2019-01-01'),)))
        with patch.object(Path,'read_bytes',side_effect=AssertionError('actual CLOSE before model-source grant')):denied(lambda:load(None))
        result=dict(passed=True,synthetic_only=True,actual_CLOSE_reads=0,actual_model_or_Y_reads=0,network_calls=0,
            model_DEV_source_allowed=False,log_or_ratio_computed=False,model_parameters=False,code_digest=G.code_digest())
    finally:socket.socket.connect=old
    (G.HERE/'PREPARATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: CBOE DEV pair/window/unit/prefix fixtures; actual CLOSE/model/Y0')
if __name__=='__main__':main()
