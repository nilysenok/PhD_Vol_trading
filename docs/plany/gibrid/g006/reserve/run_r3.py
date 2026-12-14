"""One R3 run restricted to val2018 after an independent approval."""
import hashlib
import json
import subprocess
import sys
import pandas as pd
from cross_r3 import evaluate,join,KEYS,FORECASTS
from report_r3 import summarize
from run_r2 import HERE,ROOT,CAL,KEY,COUNT,NAMES,SRC,year,sha,validate,calendar

OUT = HERE/'r3'
CACHE = ROOT/'data/regen/gl3v_gibrid/g006/r3'
ADMIT = HERE.parent/'checks/r3/ADMISSION.json'


def load_raw():
    m = pd.read_csv(HERE.parents[1]/'krug_36/MANIFEST.csv')
    r2 = pd.read_csv(HERE/'r2/input.csv')
    files = []
    for h in COUNT:
        for k,name in NAMES.items():
            path = SRC/f'{name}_T2019_h{h}.parquet'
            want = m.loc[(m.period=='T2019')&(m.h==h)&(m.path==str(path)),'sha256'].item()
            if sha(path)!=want or want!=r2.loc[r2.name==path.name,'sha256'].item():
                raise ValueError('SHA')
            files.append((h,k,path,want))
    c = pd.read_parquet(CAL,columns=['ticker','date','rv'],filters=year('date'))
    rows,raw = [],{}
    for h,k,path,want in files:
        p = pd.read_parquet(path,columns=KEY+['f','rol','step'],
                            filters=[('rol','==','val2018')]+year('date')+year('tp'))
        p = p.sort_values(KEYS).reset_index(drop=True)
        reference = calendar(c,h)
        validate(p,reference,h)
        if h not in raw:
            raw[h] = p[KEY].copy()
        pd.testing.assert_frame_equal(p[KEY],raw[h][KEY],check_exact=True)
        raw[h][k.upper()] = p.f
        rows.append(dict(h=h,name=path.name,sha256=want,n=len(p),valid=len(reference)))
    inputs = pd.DataFrame(rows)
    pd.testing.assert_frame_equal(inputs,r2,check_exact=True)
    b = join(raw)
    for h in (1,5):
        raw[h]['rv'] = 0.
    pd.testing.assert_frame_equal(join(raw),b,check_exact=True)
    return inputs,b


def compare_r2(r):
    path = CACHE.parent/'r2/h22.parquet'
    m = pd.read_csv(HERE/'r2/manifest.csv')
    if sha(path)!=m.loc[m.file==str(path.relative_to(ROOT)),'sha256'].item():
        raise ValueError('R2 SHA')
    a = pd.read_parquet(path).rename(columns={'f':'F','g':'G','ua':'u','wa':'D0'})
    if r.groupby('quarter').size().to_dict()!={2:1088,3:1105,4:731}:
        raise ValueError('quarter count')
    cols = KEY+['F','G','quarter','u','D0','weight','quarter_weight']
    def ordered(p):
        return p[cols].sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(a),ordered(r),check_exact=True)
    import numpy as np
    ratio = (r.set_index(KEYS).m0/r.set_index(KEYS).F).sort_index()
    np.testing.assert_allclose(ratio,a.set_index(KEYS).za.sort_index(),rtol=1e-12,atol=0.)


def prefix_log(inputs,p):
    version = [sha(HERE/f) for f in ('R3.md','cross_r3.py','switch_r2.py','run_r3.py','report_r3.py')]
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
        known.to_parquet(folder/'history.parquet',index=False)
        block[KEYS+FORECASTS].to_parquet(folder/'queries.parquet',index=False)
        block[KEY].to_parquet(folder/'facts.parquet',index=False)
        rows.append(dict(**spec,key=key,known=len(known),n=len(block),last_tp=known.tp.max()))
    pd.DataFrame(rows).to_csv(OUT/'prefix.csv',index=False)


def main():
    if sys.argv[1:]!=['--admitted-val2018'] or OUT.exists() or CACHE.exists():
        raise SystemExit('missing admission or existing output')
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='gl3-v-gibrid' or ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('worktree')
    card = subprocess.check_output(['git','show','c41470c8d:'+str((HERE/'R3.md').relative_to(ROOT))],cwd=ROOT)
    permit = json.loads(ADMIT.read_text())
    if (card!=(HERE/'R3.md').read_bytes() or permit['status']!='PASS_VAL2018_OFFLINE'
            or permit['card_sha256']!=sha(HERE/'R3.md')):
        raise ValueError('approval')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','test_r3.py'],
                    cwd=HERE,check=True)
    inputs,p = load_raw()
    rows = evaluate(p)
    compare_r2(rows)
    CACHE.mkdir(parents=True)
    OUT.mkdir()
    prefix_log(inputs,p)
    rows.to_parquet(CACHE/'h22.parquet',index=False)
    inputs.to_csv(OUT/'input.csv',index=False)
    for name,value in summarize(rows).items():
        value.to_csv(OUT/f'{name}.csv',index=False)
    files = sorted([*OUT.glob('*.csv'),*CACHE.rglob('*.parquet'),ADMIT,HERE/'R3.md',
                    HERE/'r2/manifest.csv',HERE/'run_r2.py',HERE/'switch_r2.py',
                    HERE/'cross_r3.py',HERE/'report_r3.py',HERE/'run_r3.py',HERE/'test_r3.py'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        OUT/'manifest.csv',index=False)


if __name__=='__main__':
    main()
