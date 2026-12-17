"""Authorized raw-string comparison of ALL990 keys, no Decimal conversion."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import csv,json
from ..source_alfred_bulk_civil_forensic.reader import raw_prefixes
from ..source_alfred_bulk_parity.parity import solo_raw
from ..source_alfred_bulk_parity.metadata import Schema,need
BASE=Path(__file__).resolve().parents[1];REPO=BASE.parents[2]
def main():
    frozen=BASE/'source_alfred_bulk_civil_audit'
    bank=json.loads((frozen/'BANK_CHECKPOINT_REVIEWED.json').read_text());v2=json.loads((frozen/'V2_CHECKPOINT_LOCAL.json').read_text())
    with (BASE/'source_alfred_bulk_civil_plan/BATCHES.csv').open() as inp:rows=list(csv.DictReader(inp))
    carriers={r['batch_id']:r for r in bank['carriers']};raw={}
    for row in rows:
        r=carriers[row['batch_id']];blob=(REPO/r['body']).read_bytes();need(sha256(blob).hexdigest()==r['body_sha256'],'bankSHA')
        prefix,_=raw_prefixes(blob,row);raw.update(prefix)
    results=[]
    for r in v2['records']:
        body=(REPO/r['body']).read_bytes();need(sha256(body).hexdigest()==r['body_sha256'],'soloSHA')
        binding=dict(series=r['series'],vintage=r['vintage'],observation_start=r['start'],observation_end=r['end'],body_sha256=r['body_sha256'])
        schema=Schema(r['series'],(r['vintage'],),r['start'],r['end'],'README.txt','unused.csv')
        parsed=solo_raw(binding,body,schema);solo={str(d):values[0] for d,values in parsed.items() if values[0] not in ('.','')}
        bulk=raw[(r['series'],r['vintage'])];both=set(bulk)&set(solo)
        changed=[d for d in sorted(both) if bulk[d]!=solo[d]]
        missing=sorted(set(solo)-set(bulk));extra=sorted(set(bulk)-set(solo))
        def digest(token):return sha256(token.encode()).hexdigest()
        results.append(dict(key=r['key'],series=r['series'],vintage=r['vintage'],bank_candidate_dates=len(bulk),solo_candidate_dates=len(solo),
            bank_only_dates=[dict(date=d,token_sha256=digest(bulk[d])) for d in extra],
            solo_only_dates=[dict(date=d,token_sha256=digest(solo[d])) for d in missing],
            literal_token_changes=[dict(date=d,bank_token_sha256=digest(bulk[d]),solo_token_sha256=digest(solo[d])) for d in changed],
            literal_equal_candidates=len(both)-len(changed)))
    support=[r for r in results if r['bank_only_dates'] or r['solo_only_dates']]
    changed=[r for r in results if r['literal_token_changes']]
    report=dict(kind='NONMISSING_CANDIDATE_RAW_SUPPORT_NOT_DECIMAL_EQUIVALENCE',keys=len(results),
        support_mismatch_keys=len(support),literal_token_mismatch_keys=len(changed),
        support_by_series=dict(Counter(r['series'] for r in support)),
        support_by_month=dict(Counter(r['vintage'][:7] for r in support)),
        bank_only_dates=sum(len(r['bank_only_dates']) for r in results),solo_only_dates=sum(len(r['solo_only_dates']) for r in results),
        literal_token_changes=sum(len(r['literal_token_changes']) for r in results),details=results,
        numeric_conversions=0,raw_values_exposed=False,provider_reason='UNKNOWN',wholebank_passed=False,
        source_model_admission=False,predictor_admission=False)
    target=Path(__file__).with_name('ALL990_RAW_PREFIX.json')
    with target.open('x') as out:json.dump(report,out,indent=2);out.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='details'}))
    for r in support:print(json.dumps(r))
if __name__=='__main__':main()
