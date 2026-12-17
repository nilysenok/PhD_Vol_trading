"""Raw literal hash matches only; no numeric parsing or causal inference."""
from pathlib import Path
from hashlib import sha256
import json,csv
from ..source_alfred_bulk_parity.metadata import Schema,inspect
from ..source_alfred_bulk_parity.parity import raw_rows
BASE=Path(__file__).resolve().parents[1];REPO=BASE.parents[2]
def main():
    frozen=json.loads((BASE/'source_alfred_bulk_civil_audit/BANK_CHECKPOINT_REVIEWED.json').read_text())
    with (BASE/'source_alfred_bulk_civil_plan/BATCHES.csv').open() as inp:rows={r['batch_id']:r for r in csv.DictReader(inp)}
    diagnosis=json.loads(Path(__file__).with_name('FUTURE_CELLS.json').read_text());result=[]
    carriers={r['batch_id']:r for r in frozen['carriers']}
    for batch in diagnosis['batches']:
        row=rows[batch['batch_id']];ds=tuple(row['vintages'].split());blob=(REPO/carriers[row['batch_id']]['body']).read_bytes()
        assert sha256(blob).hexdigest()==carriers[row['batch_id']]['body_sha256']
        meta=inspect(blob,Schema(row['series'],ds,row['obs_start'],row['obs_end'],'README.txt','vintages_starting_'+ds[0]+'.csv'))
        raw=raw_rows(meta['data_remainder'],',',len(ds)+1,row['obs_start'],row['obs_end'])
        for cell in batch['details']:
            index=cell['column_ordinal']-1;v=cell['vintage'];digest=cell['raw_token_sha256']
            same=[str(d) for d,values in raw.items() if str(d)<=v and sha256(values[index].encode()).hexdigest()==digest]
            result.append(dict(batch_id=row['batch_id'],vintage=v,observation_date=cell['observation_date'],
                raw_token_sha256=digest,literal_prior_matching_dates=same))
    out=dict(matches=result,numeric_conversions=0,historical_knowledge_inferred=False,provider_reason='UNKNOWN')
    with Path(__file__).with_name('LITERAL_DUPLICATES.json').open('x') as stream:json.dump(out,stream,indent=2);stream.write('\n')
    print(json.dumps(out))
if __name__=='__main__':main()
