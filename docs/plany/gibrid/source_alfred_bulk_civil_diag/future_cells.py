"""Authorized raw-string diagnostic: no Decimal/float/model/network operations."""
from pathlib import Path
from hashlib import sha256
import csv,json,re
from ..source_alfred_bulk_parity.metadata import Schema,inspect,need
from ..source_alfred_bulk_parity.parity import raw_rows
BASE=Path(__file__).resolve().parents[1]
REPO=BASE.parents[2]

def category(token):
    if token in ('.',''):return 'ALLOWLIST_MISSING'
    if not token.strip():return 'WHITESPACE_ONLY'
    if token.upper() in ('NA','N/A','NAN','NULL','NONE','MISSING'):return 'MISSING_LIKE_WORD_NOT_ALLOWLIST'
    if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token):return 'NUMBER_LIKE_STRING'
    return 'OTHER_RAW_STRING'

def main():
    frozen=BASE/'source_alfred_bulk_civil_audit/BANK_CHECKPOINT_REVIEWED.json'
    bank=json.loads(frozen.read_text())
    with (BASE/'source_alfred_bulk_civil_plan/BATCHES.csv').open() as inp:rows=list(csv.DictReader(inp))
    records={r['batch_id']:r for r in bank['carriers']};out=[]
    for row in rows:
        entry=records[row['batch_id']];body=(REPO/entry['body']).read_bytes()
        need(sha256(body).hexdigest()==entry['body_sha256'],'frozen artifact SHA')
        ds=tuple(row['vintages'].split());schema=Schema(row['series'],ds,row['obs_start'],row['obs_end'],
            'README.txt','vintages_starting_'+ds[0]+'.csv',max_uncompressed=5000000)
        checked=inspect(body,schema)
        need(checked['vintage_order']==ds,'exactheadercolumnmapping')
        raw=raw_rows(checked['data_remainder'],',',len(ds)+1,row['obs_start'],row['obs_end'])
        bad=[]
        for d,values in raw.items():
            for ordinal,(vintage,token) in enumerate(zip(ds,values),1):
                if str(d)>vintage and token not in ('.',''):
                    bad.append(dict(batch_id=row['batch_id'],observation_date=str(d),vintage=vintage,
                        column_ordinal=ordinal,column_name=checked['header'][ordinal],
                        token_category=category(token),raw_token_sha256=sha256(token.encode()).hexdigest(),
                        token_characters=len(token)))
        if bad:out.append(dict(batch_id=row['batch_id'],offending_cells=len(bad),first=bad[0],last=bad[-1],
            categories=sorted({b['token_category'] for b in bad}),details=bad))
    result=dict(kind='RAW_FUTURE_CELL_DIAGNOSTIC',bank_snapshot_sha256=sha256(frozen.read_bytes()).hexdigest(),
        affected_batches=len(out),offending_cells=sum(x['offending_cells'] for x in out),batches=out,
        numeric_conversions=0,raw_values_exposed=False,network_requests=0,source_model_admission=False,predictor_admission=False)
    target=Path(__file__).with_name('FUTURE_CELLS.json')
    with target.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='batches'}))
    for batch in out:print(json.dumps({k:v for k,v in batch.items() if k!='details'}))

if __name__=='__main__':main()
