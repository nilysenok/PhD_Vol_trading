"""One R5 run on val2018 h22. Isolated prefix snapshots and R4 checks."""
import hashlib
import json
import subprocess
import sys
import pandas as pd
from personal_r5 import evaluate,KEYS,FORECASTS
from report_r5 import summarize
from run_r2 import HERE,ROOT,KEY,sha
from run_r3 import load_raw

OUT = HERE/'r5'
CACHE = ROOT/'data/regen/gl3v_gibrid/g006/r5'
ADMIT = HERE.parent/'checks/r5/ADMISSION.json'
CODE = [HERE/name for name in ('R5.md','personal_r5.py','report_r5.py','run_r5.py',
        'bounds_r4.py','run_r3.py','cross_r3.py','report_r3.py','run_r2.py','switch_r2.py')]


def verified_r4(path,manifest):
    expected = manifest.loc[manifest.file==str(path.relative_to(ROOT)),'sha256'].item()
    if sha(path)!=expected:
        raise ValueError('R4 SHA')
    return pd.read_parquet(path)


def audit_r4(rows,manifest):
    r4 = verified_r4(CACHE.parent/'r4/h22.parquet',manifest)
    if rows.groupby('quarter').size().to_dict()!={2:1088,3:1105,4:731}:
        raise ValueError('quarter count')
    cols = KEY+FORECASTS+['quarter','weight','quarter_weight','B_M','D_M','M','t']
    def ordered(p):
        return p[cols].sort_values(KEYS).reset_index(drop=True)
    names = {'B':'B_M','D':'D_M','M0':'M','dbar':'t'}
    pd.testing.assert_frame_equal(ordered(rows),ordered(r4.rename(columns=names)),check_exact=True)


def snapshots(inputs,p,manifest):
    version = [sha(f) for f in CODE+[ADMIT]]
    r4 = pd.read_csv(HERE/'r4/prefix.csv')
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
        prior = CACHE.parent/'r4'/r4.loc[r4.quarter==q,'key'].item()
        for name,value in [('history',known),('queries',block[KEYS+FORECASTS]),('facts',block[KEY])]:
            other = verified_r4(prior/f'{name}.parquet',manifest)
            pd.testing.assert_frame_equal(other,value.reset_index(drop=True),check_exact=True)
            value.to_parquet(folder/f'{name}.parquet',index=False)
        rows.append(dict(**spec,key=key,known=len(known),n=len(block),last_tp=known.tp.max()))
    pd.DataFrame(rows).to_csv(OUT/'prefix.csv',index=False)


def main():
    if sys.argv[1:]!=['--admitted-val2018'] or OUT.exists() or CACHE.exists():
        raise SystemExit('missing admission or existing output')
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='gl3-v-gibrid' or ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('worktree')
    card = subprocess.check_output(['git','show','0882fc3c3:'+str((HERE/'R5.md').relative_to(ROOT))],cwd=ROOT)
    permit = json.loads(ADMIT.read_text())
    if (card!=(HERE/'R5.md').read_bytes() or permit['status']!='PASS_VAL2018_OFFLINE'
            or permit['card_sha256']!=sha(HERE/'R5.md')):
        raise ValueError('approval')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','test_r5.py'],
                    cwd=HERE,check=True)
    r4 = pd.read_csv(HERE/'r4/manifest.csv')
    inputs,p = load_raw()
    pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/'r4/input.csv'),check_exact=True)
    pd.testing.assert_frame_equal(inputs,pd.read_csv(HERE/'r3/input.csv'),check_exact=True)
    names = sorted(permit['tickers'])
    if len(names)!=17 or len(set(names))!=17 or sorted(p.ticker.unique())!=names:
        raise ValueError('roster')
    CACHE.mkdir(parents=True)
    OUT.mkdir()
    snapshots(inputs,p,r4)
    inputs.to_csv(OUT/'input.csv',index=False)
    rows = evaluate(p,names)
    audit_r4(rows,r4)
    rows.to_parquet(CACHE/'h22.parquet',index=False)
    for name,value in summarize(rows).items():
        value.to_csv(OUT/f'{name}.csv',index=False)
    files = sorted([*OUT.glob('*.csv'),*CACHE.rglob('*.parquet'),ADMIT,*CODE,
                    HERE/'r4/manifest.csv',HERE/'test_r5.py'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        OUT/'manifest.csv',index=False)


if __name__=='__main__':
    main()
