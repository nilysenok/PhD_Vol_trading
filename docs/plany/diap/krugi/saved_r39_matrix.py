"""Independent saved-only correlation checks on the two audited reference archives."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from reference39 import ROLES, ROOT, CEL, BASE, require, verify_table, file_sha
from reference39_check import compare
from saved_corr117 import inputs, helpers, portfolio, WINDOW


def matrix(root,role):
    books,sha = inputs(role)
    previous = json.loads((BASE.parent/'state/saved_corr117.json').read_text())
    require(sha==previous[role]['sha'],'saved inputs')
    days,rate = books[0]
    names = sorted(days.ticker.unique())
    if role=='author':
        frame = helpers()[0].ryad_portfelya(days,rate,WINDOW,names)
        weekly = lambda s:s.groupby(s.index.to_period('W-FRI')).sum()
        corr = lambda x,y:float(x.corr(y))
    else:
        frame = portfolio(days,rate,names,WINDOW)[0]
        weekly = lambda s:s.resample('W-FRI').sum(min_count=1).dropna()
        corr = lambda x,y:float(np.corrcoef(x,y)[0,1])
    out = {}
    for item in json.loads((root/'result.json').read_text()):
        ref = verify_table(root,item['tables']['returns']).set_index('date')
        x,y = frame[['r','total']].align(ref,join='inner')
        require(x.index.is_unique and len(x)>1 and x.index.max()<=WINDOW[1],'dates')
        a,b = weekly(x.r),weekly(y.r)
        require(a.index.equals(b.index),'weeks')
        values = [corr(x.r,y.r),corr(a,b),corr(x.total,y.total)]
        require(np.isfinite(values).all(),'undefined correlation')
        out[item['start']['name']] = dict(days=len(x),weeks=len(a),values=values,passed=max(values)<.7)
    return dict(rows=out,sha=sha)


def check():
    roots = [ROOT/f'data/run/diap_r39_{role}_01' for role in ROLES]
    result = compare(roots,CEL)
    evidence = json.loads((BASE/'c117_evidence.json').read_text())
    require(evidence['survivors']==['C117:S5-3'],'eligibility')
    result['roles'] = {role:matrix(root,role) for root,role in zip(roots,ROLES)}
    a,b = [result['roles'][r]['rows'] for r in ROLES]
    require(len(a)==39 and a.keys()==b.keys(),'identity')
    for key in a:
        require(all(a[key][k]==b[key][k] for k in ('days','weeks','passed')),'gate discrepancy')
        np.testing.assert_allclose(a[key]['values'],b[key]['values'],atol=2e-12,rtol=0)
    result['failed'] = [k for k in a if not a[k]['passed']]
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    check()
