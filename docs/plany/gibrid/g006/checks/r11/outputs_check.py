"""R11 metadata/publication checks; source implementation hashes deliberately not read."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd
from inputs import HERE,RES,PROJECT


def main(authorized):
    assert authorized and json.loads((HERE/'CHECK.json').read_text())['status']=='PASS'
    frozen=json.loads((HERE/'FROZEN.json').read_text())
    assert frozen['cells']==68 and frozen['rows']==4284 and frozen['actions']==1053 and frozen['loss_cells']==4511052
    own=pd.read_csv(HERE/'INPUTS.csv',dtype=str);pred=own[own.kind.eq('forecast')].copy();pred['j']=pd.to_numeric(pred.j).astype(int);pred=pred.sort_values('j')
    source=pd.read_csv(RES/'r11/out/inputs.csv',dtype=str)
    assert len(source)==1053 and source.j.astype(int).to_list()==list(range(1053))
    assert source.rule.to_list()==pred.rule.to_list() and source.sha.to_list()==pred.sha.to_list()
    assert source.n.eq('4284').all() and source.date_max.eq('2019-12-30').all()
    manifest=pd.read_csv(RES/'r11/out/manifest.csv',dtype=str);assert not manifest.path.duplicated().any()
    allowed={str((RES/name).relative_to(PROJECT)) for name in ['R11.md','inventory.csv','r1/roster.csv','r10b/out/bounds.csv','r9/out/matrix.csv']}
    allowed|={str((RES/'r11/out'/name).relative_to(PROJECT)) for name in ['bounds.csv','cells.jsonl','certificate.json','inputs.csv','keys.csv','register.csv','tests.txt']}
    checked=[];skipped=[]
    for row in manifest.itertuples():
        if row.path.endswith('.py') and row.path.startswith('docs/plany/gibrid/g006/reserve/r11/'):
            skipped.append(row.path);continue
        assert row.path in allowed
        assert hashlib.sha256((PROJECT/row.path).read_bytes()).hexdigest()==row.sha256
        checked.append(row.path)
    assert set(checked)==allowed
    result=dict(status='PASS',forecast_inputs=1053,keys=4284,artifact_hashes=len(checked),implementation_hashes_not_read=len(skipped),names=17,actions=1053)
    (HERE/'OUTPUTS_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--authorized',action='store_true');main(p.parse_args().authorized)
