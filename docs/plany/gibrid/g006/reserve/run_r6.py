"""R6, only val2018 h22. Explicit admission and no overwrites."""
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
from decimal import Decimal as D, localcontext
from run_r2 import HERE,ROOT,KEY,sha
from run_r3 import load_raw
from factors_r6 import QUERY,KEYS,NAMES,RAW,PREC,ONE,predict
from report_r6 import summarize

OUT = HERE/'r6'
CACHE = ROOT/'data/regen/gl3v_gibrid/g006/r6'
ADMIT = HERE.parent/'checks/r6/ADMISSION.json'
CODE = [HERE/name for name in ('R6.md','R6_PROPOSAL.md','factors_r6.py','report_r6.py',
        'run_r6.py','run_r3.py','cross_r3.py','report_r3.py','run_r2.py','switch_r2.py')]


def audit_r5(rows,inputs):
    # The reference is accessed only after all R6 results have been calculated.
    manifest = pd.read_csv(HERE/'r5/manifest.csv')
    path = CACHE.parent/'r5/h22.parquet'
    if sha(path)!=manifest.loc[manifest.file==str(path.relative_to(ROOT)),'sha256'].item():
        raise ValueError('R5 SHA')
    pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/'r5/input.csv'),check_exact=True)
    prior = pd.read_parquet(path,columns=KEY+['quarter','F','G','a','A_C','A_M'])
    left = rows.sort_values(KEYS).reset_index(drop=True)
    right = prior.sort_values(KEYS).reset_index(drop=True)
    cols = KEY+['quarter','F','G']
    pd.testing.assert_frame_equal(left[cols],right[cols],check_exact=True)
    np.testing.assert_allclose(left.a.astype(float),right.a,atol=1.e-10,rtol=0.)
    np.testing.assert_allclose(left[['C','H']].astype(float),right[['A_C','A_M']],atol=0.,rtol=1.e-12)


def evaluate(p,names):
    result,table,convergence = [],[],[]
    for q in (2,3,4):
        tau = pd.Timestamp(2018,3*q-2,1)
        targets = p[p.date.dt.quarter.eq(q)].reset_index(drop=True)
        queries = targets[QUERY]
        r,cells,info = predict(p,queries,tau,names)
        aged = p[p.tp<tau]
        altered = p.copy()
        altered.loc[p.tp>=tau,'rv'] = np.nan
        for other in (aged,altered):
            cmp,c,stats = predict(other,queries,tau,names)
            pd.testing.assert_frame_equal(r,cmp,check_exact=True)
            if c!=cells or info!=stats:
                raise ValueError('future dependence')
        first = queries.date.eq(queries.date.min())
        isolated = predict(aged,queries[first],tau,names)[0]
        pd.testing.assert_frame_equal(r[first].reset_index(drop=True),isolated,check_exact=True)
        result.append(r.assign(quarter=q,tp=targets.tp,rv=targets.rv))
        table.extend(dict(quarter=q,**row) for row in cells.values())
        convergence.append(dict(quarter=q,**info))
    b = pd.concat(result,ignore_index=True)
    if set(b.ticker)!=set(names) or not b.groupby('quarter').ticker.nunique().eq(17).all():
        raise ValueError('universe')
    with localcontext() as ctx:
        ctx.prec = PREC
        b['weight'] = b.groupby('ticker').rv.transform('size').map(lambda n:ONE/(17*n))
        b['quarter_weight'] = b.groupby(['quarter','ticker']).rv.transform('size').map(lambda n:ONE/(17*n))
    return b,pd.DataFrame(table),pd.DataFrame(convergence)


def snapshots(inputs,p):
    version = [sha(f) for f in CODE+[ADMIT]]
    rows = []
    for q in (2,3,4):
        tau = pd.Timestamp(2018,3*q-2,1)
        spec = dict(h=22,period='val2018',quarter=q,tau=str(tau.date()),boundary='tp<tau,date<tau')
        raw = json.dumps([spec,version,inputs.sha256.tolist()],sort_keys=True).encode()
        key = hashlib.sha256(raw).hexdigest()
        folder = CACHE/key
        folder.mkdir()
        known = p.loc[(p.date<tau)&(p.tp<tau)]
        block = p.loc[p.date.dt.quarter.eq(q)]
        for name,value in [('history',known),('queries',block[QUERY]),('facts',block[KEY])]:
            value.to_parquet(folder/f'{name}.parquet',index=False)
        rows.append(dict(**spec,key=key,known=len(known),n=len(block),last_tp=known.tp.max()))
    pd.DataFrame(rows).to_csv(OUT/'prefix.csv',index=False)


def main():
    if sys.argv[1:]!=['--admitted-val2018'] or OUT.exists() or CACHE.exists():
        raise SystemExit('missing admission or existing output')
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='gl3-v-gibrid' or ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('worktree')
    card = subprocess.check_output(['git','show','d810c4c16:'+str((HERE/'R6.md').relative_to(ROOT))],cwd=ROOT)
    permit = json.loads(ADMIT.read_text())
    if (card!=(HERE/'R6.md').read_bytes() or permit['status']!='PASS_VAL2018_OFFLINE'
            or permit['card_sha256']!=sha(HERE/'R6.md')):
        raise ValueError('approval')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','test_r6.py'],
                    cwd=HERE,check=True)
    inputs,p = load_raw()
    for prior in ('r3','r4'):
        pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/prior/'input.csv'),check_exact=True)
    names = sorted(permit['tickers'])
    if len(names)!=17 or len(set(names))!=17 or sorted(p.ticker.unique())!=names:
        raise ValueError('roster')
    if p.groupby(p.date.dt.quarter).size().loc[[2,3,4]].tolist()!=[1088,1105,731]:
        raise ValueError('quarter count')
    CACHE.mkdir(parents=True)
    OUT.mkdir()
    snapshots(inputs,p)
    inputs.to_csv(OUT/'input.csv',index=False)
    rows,cells,info = evaluate(p,names)
    tables = summarize(rows)
    audit_r5(rows,inputs)
    cells.to_csv(OUT/'cells.csv',index=False)
    info.to_csv(OUT/'convergence.csv',index=False)
    numeric = NAMES+RAW+['a','lower','upper','weight','quarter_weight']
    rows.astype({k:float for k in numeric}).to_parquet(CACHE/'h22.parquet',index=False)
    for name,value in tables.items():
        value.to_csv(OUT/f'{name}.csv',index=False)
    files = sorted([*OUT.glob('*.csv'),*CACHE.rglob('*.parquet'),ADMIT,*CODE,
                    HERE/'r5/manifest.csv',HERE/'test_r6.py',HERE/'compare_r6_synthetic.py'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        OUT/'manifest.csv',index=False)


if __name__=='__main__':
    main()
