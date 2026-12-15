"""Compare only after independent S16 output freeze; no source rows are read."""
from pathlib import Path
import hashlib
import json
import pandas as pd
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]

def main():
    frozen=json.loads((OUT/'FROZEN.json').read_text())
    for name in ('sources','common','frequency','nesting'):
        path=OUT/f'{name}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen[path.name]
    assert hashlib.sha256((OUT/'audit.py').read_bytes()).hexdigest()==frozen['code_sha256']
    records={}
    for name,keys in [('sources',['end','instrument']),('common',['end']),('frequency',['end','intervals'])]:
        a=pd.read_csv(OUT/f'{name}.csv',keep_default_na=False).set_index(keys,verify_integrity=True).sort_index()
        b=pd.read_csv(ROOT/f'sources/s16/{name}.csv',keep_default_na=False).set_index(keys,verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(a,b,check_exact=True,check_like=True)
        records[name]=dict(rows=len(a),columns=list(a.columns),status='PASS_EXACT')
        print('PASS',name,len(a),'all keys, counts, dates and hashes exactly',flush=True)
    common=pd.read_csv(OUT/'common.csv',keep_default_na=False)
    first=int(common.full_days.iloc[0]);records['first_prefix_full_days']=first
    records['full_grid_as_general_rule']='UNSUITABLE_BY_SECTION20' if first==0 else 'CONDITIONAL_SUPPORT_ONLY'
    records['admission']='TECHNICAL_RESEARCH_ONLY_NO_POINT_IN_TIME_VERSION_AUDIT'
    records['forecasts']=records['loss_openings']=0
    (OUT/'COMPARE.json').write_text(json.dumps(records,indent=2)+'\n')
    print('PASS independent S16; §20 first prefix full days',first,flush=True)
if __name__=='__main__':main()
