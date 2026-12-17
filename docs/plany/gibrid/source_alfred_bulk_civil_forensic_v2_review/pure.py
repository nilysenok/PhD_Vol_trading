"""Independent exact ALL-key mismatch diagnostic fixtures; no source values."""
from decimal import Decimal
from hashlib import sha256
import json
from ..source_alfred_bulk_civil_forensic_v2.compare import compare_all,value_sha
from ..source_alfred_bulk_civil_forensic_review.pure import run as prefix_pure
from ..source_alfred_bulk_civil_audit_review.pure import denied


def run():
    p=prefix_pure()
    bank={('VXVCLS','2014-11-17'):{'2014-11-14':Decimal('1'),'2014-11-17':Decimal('2')},
        ('VIXCLS','2014-11-17'):{'2014-11-14':Decimal('1.00000000000000000000000000001')},
        ('VIXCLS','2014-11-18'):{'2014-11-14':Decimal('-0')}}
    solo={('VXVCLS','2014-11-17'):{'2014-11-14':Decimal('1.00')},
        ('VIXCLS','2014-11-17'):{'2014-11-13':Decimal('-3'),'2014-11-14':Decimal('1.00000000000000000000000000002')},
        ('VIXCLS','2014-11-18'):{'2014-11-14':Decimal('0.00')}}
    actual=compare_all(bank,solo)
    expected=dict(compared_keys=3,support_mismatch_keys=2,value_mismatch_keys=1,any_mismatch_keys=2,
        bank_only_dates=1,solo_only_dates=1,value_mismatch_dates=1,equal_common_dates=2)
    assert {k:actual[k] for k in expected}==expected
    details={(r['series'],r['vintage']):r for r in actual['details']};assert set(details)==set(solo)
    assert details[('VXVCLS','2014-11-17')]['bank_only_dates']==[dict(date='2014-11-17',value_sha256=sha256(json.dumps([0,[2],0],separators=(',',':')).encode()).hexdigest())]
    assert details[('VIXCLS','2014-11-17')]['value_mismatches'][0]['date']=='2014-11-14'
    assert details[('VIXCLS','2014-11-18')]['support_equal'] and details[('VIXCLS','2014-11-18')]['values_on_common_equal']
    assert value_sha(Decimal('1.00'))==value_sha(Decimal('1'))
    assert value_sha(Decimal('-0'))==value_sha(Decimal('0.000'))
    denied(lambda:compare_all(bank,{('UNKNOWN','2014-11-17'):{}}))
    assert actual['no_first_mismatch_abort'] and actual['no_tolerance'] and actual['no_fill'] and not actual['raw_values_exposed']
    return dict(passed=True,synthetic_only=True,full_union_support_reported=True,
        all_keys_after_first_mismatch=True,exact_Decimal_changes=True,canonical_hashes_no_raw_values=True,
        preserved_prefix_scope=p,actual_source_numeric_reads=0,network_calls=0)


if __name__=='__main__':print(run())
