"""ALL-key diagnostics, exact Decimal equality; only numeric hashes are emitted."""
from hashlib import sha256
import json
from ..source_alfred_bulk_parity.metadata import need

def value_sha(value):
    sign,digits,exponent=value.as_tuple();digits=list(digits)
    while len(digits)>1 and digits[-1]==0:digits.pop();exponent+=1
    if not any(digits):sign,digits,exponent=0,[0],0
    return sha256(json.dumps([sign,digits,exponent],separators=(',',':')).encode()).hexdigest()

def compare_all(bank,solo):
    need(set(solo)<=set(bank),'reference key outside bank')
    details=[]
    for key in sorted(solo):
        a=bank[key];b=solo[key];both=set(a)&set(b)
        changed=[d for d in sorted(both) if a[d]!=b[d]]
        extra=sorted(set(a)-set(b));missing=sorted(set(b)-set(a))
        details.append(dict(series=key[0],vintage=key[1],bank_finite_dates=len(a),solo_finite_dates=len(b),
            bank_only_dates=[dict(date=d,value_sha256=value_sha(a[d])) for d in extra],
            solo_only_dates=[dict(date=d,value_sha256=value_sha(b[d])) for d in missing],
            value_mismatches=[dict(date=d,bank_value_sha256=value_sha(a[d]),solo_value_sha256=value_sha(b[d])) for d in changed],
            equal_common_dates=len(both)-len(changed),support_equal=not(extra or missing),values_on_common_equal=not changed))
    support=sum(not r['support_equal'] for r in details);values=sum(not r['values_on_common_equal'] for r in details)
    return dict(compared_keys=len(details),support_mismatch_keys=support,value_mismatch_keys=values,
        any_mismatch_keys=sum(not(r['support_equal'] and r['values_on_common_equal']) for r in details),
        bank_only_dates=sum(len(r['bank_only_dates']) for r in details),solo_only_dates=sum(len(r['solo_only_dates']) for r in details),
        value_mismatch_dates=sum(len(r['value_mismatches']) for r in details),
        equal_common_dates=sum(r['equal_common_dates'] for r in details),details=details,
        no_first_mismatch_abort=True,no_tolerance=True,no_fill=True,raw_values_exposed=False)
