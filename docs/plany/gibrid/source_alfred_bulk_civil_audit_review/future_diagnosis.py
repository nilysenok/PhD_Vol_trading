"""Root-authorized failed-mask diagnosis: no Decimal or token-value output."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import csv,json,re,sys
HERE=Path(__file__).resolve().parent
BASE=HERE.parent;REPO=BASE.parents[2]


def verify():
    p=BASE/'source_alfred_bulk_civil_audit/BANK_CHECKPOINT_REVIEWED.json'
    bank=json.loads(p.read_text());records={r['batch_id']:r for r in bank['carriers']}
    with (BASE/'source_alfred_bulk_civil_plan/BATCHES.csv').open() as stream:plan=list(csv.DictReader(stream))
    failures=[];counts={};total=0
    for row in plan:
        item=records[row['batch_id']];body=(REPO/item['body']).read_bytes()
        assert sha256(body).hexdigest()==item['body_sha256']
        record_path=REPO/item['record'];assert sha256(record_path.read_bytes()).hexdigest()==item['record_sha256']
        meta=json.loads(record_path.read_text())['metadata']
        with ZipFile(BytesIO(body)) as archive:data=archive.read(meta['data_member'])
        assert sha256(data).hexdigest()==meta['member_sha256'][meta['data_member']]
        points=list(csv.reader(data.decode('utf-8-sig').splitlines()));assert points[0]==meta['header']
        ds=meta['vintage_order'];assert ds==row['vintages'].split()
        count=0
        for record in points[1:]:
            assert len(record)==len(ds)+1
            observed=record[0]
            for D,token in zip(ds,record[1:]):
                if observed>D and token not in ('','.'):
                    count+=1
                    if len(failures)<20:
                        failures.append(dict(batch_id=row['batch_id'],series=row['series'],vintage=D,observation_date=observed,
                            token_kind='NUMERIC_LEXEME' if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token) else 'OTHER_NONMISSING',
                            token_bytes=len(token.encode()),token_sha256=sha256(token.encode()).hexdigest()))
        if count:counts[row['batch_id']]=count
        total+=count
    return dict(passed=False,diagnosis_only=True,failed_gate='SELECTED_VINTAGE_FUTURE_NONMISSING',
        first20=failures,violations_per_batch=counts,total_violations=total,
        no_Decimal_conversion=True,no_token_values_published=True,network_calls=0,
        source_model_admission=False,predictor_admission=False)


if __name__=='__main__':
    result=verify();p=HERE/'future_diagnosis.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists(),'preserve first diagnosis'
        p.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='first20'},indent=2))
    print(json.dumps(result['first20'][:1],indent=2))
