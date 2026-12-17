"""Date-only description of independently verified forensic mismatch details."""
from pathlib import Path
from datetime import date
from hashlib import sha256
from collections import Counter
import json,sys
HERE=Path(__file__).resolve().parent


def verify():
    own=json.loads((HERE/'actual_validation.json').read_text())
    p=HERE.parent/'source_alfred_bulk_civil_forensic_v2/ACTUAL_ALL990_DIAGNOSTIC.json'
    assert sha256(p.read_bytes()).hexdigest()==own['primary_result_sha256']
    report=json.loads(p.read_text())['all990_comparison'];by={};lags=Counter();widths=Counter();older=[];key_dates={}
    for series in ('VIXCLS','VXVCLS'):
        group=[d for d in report['details'] if d['series']==series]
        bad=[d for d in group if not(d['support_equal'] and d['values_on_common_equal'])]
        by[series]=dict(compared_keys=len(group),mismatch_keys=len(bad),bank_only_dates=sum(len(d['bank_only_dates']) for d in group))
        key_dates[series]={d['vintage'] for d in bad}
    for detail in report['details']:
        if detail['bank_only_dates']:widths[len(detail['bank_only_dates'])]+=1
        for cell in detail['bank_only_dates']:
            lag=(date.fromisoformat(detail['vintage'])-date.fromisoformat(cell['date'])).days;lags[lag]+=1
            if lag:older.append(dict(series=detail['series'],vintage=detail['vintage'],observation_date=cell['date'],vintage_minus_observation_days=lag))
    return dict(diagnosis_only=True,numeric_conversions=0,by_series=by,
        bank_only_vintage_minus_observation_days=dict(sorted(lags.items())),
        bank_only_dates_per_mismatched_key=dict(sorted(widths.items())),older_than_vintage=older,
        shared_mismatch_vintages=len(key_dates['VIXCLS']&key_dates['VXVCLS']),
        no_provider_mechanism_inferred=True,source_model_admission=False,predictor_admission=False)


if __name__=='__main__':
    result=verify();result=json.loads(json.dumps(result));p=HERE/'patterns.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='older_than_vintage'},indent=2))
