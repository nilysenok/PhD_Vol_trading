from pathlib import Path
import hashlib,json
import pandas as pd
HERE=Path(__file__).resolve().parent
AUTHOR=HERE.parents[1]/'parts/a662'
frozen=json.loads((HERE/'FROZEN.json').read_text())
for name,extra in [('block',[]),('ticker',['ticker']),('second',['second'])]:
    own_path=HERE/(name+'.csv')
    assert hashlib.sha256(own_path.read_bytes()).hexdigest()==frozen['outputs'][name]['sha256']
    keys=['branch','block','ready']+extra
    own=pd.read_csv(own_path,keep_default_na=False).sort_values(keys).reset_index(drop=True)
    ref=pd.read_csv(AUTHOR/(name+'.csv'),keep_default_na=False).sort_values(keys).reset_index(drop=True)
    assert set(own.columns)==set(ref.columns)
    for c in own.columns:
        assert (own[c].to_numpy()==ref[c].to_numpy()).all(),(name,c)
    print('PASS',name,len(own),hashlib.sha256((AUTHOR/(name+'.csv')).read_bytes()).hexdigest())
