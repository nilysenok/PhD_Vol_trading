"""One val2018 opening. No test2019 observations or scoring."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from switch_r2 import estimate,metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OUT = HERE/'r2'
CACHE = ROOT/'data/regen/gl3v_gibrid/g006/r2'
SRC = ROOT.parent/'PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady'
CAL = ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
KEY = ['ticker','date','tp','rv']
COUNT = {1:4301,5:4233,22:3944}
NAMES = {'f':'HARJ_K14.L6250.J5-6-8-10-12.W62.U125','g':'HARJ_K11.Jl15'}
ADMIT = HERE.parent/'checks/r2/ADMISSION.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def year(field):
    return [(field,'>=',pd.Timestamp('2018-01-01')),(field,'<',pd.Timestamp('2019-01-01'))]


def calendar(c,h):
    if (c.date.dt.year.ne(2018).any() or c.duplicated(KEY[:2]).any() or c.isna().any(axis=None)
            or c.rv.lt(0).any() or not np.isfinite(c.rv).all() or c.ticker.nunique()!=17):
        raise ValueError('calendar')
    t = c.sort_values(KEY[:2]).copy()
    t[['tp','rv']] = t.groupby('ticker',observed=True)[['date','rv']].shift(-h)
    return t.loc[t.tp.notna()&t.rv.gt(0),KEY].reset_index(drop=True)


def validate(frame,reference,h):
    if not (frame.step.eq(2019)&frame.rol.eq('val2018')&frame.date.lt(frame.tp)
            &frame.tp.dt.year.eq(2018)&frame.date.dt.year.eq(2018)).all():
        raise ValueError('window')
    if (frame.isna().any(axis=None) or frame.rv.lt(0).any() or frame.duplicated(KEY[:2]).any()
            or not (np.isfinite(frame.f)&frame.f.gt(0)).all()):
        raise ValueError('series')
    t = frame.loc[frame.rv>0].sort_values(KEY[:2]).reset_index(drop=True)
    pd.testing.assert_frame_equal(t[KEY],reference,check_dtype=False,check_exact=True)
    if len(t)!=COUNT[h]:
        raise ValueError('count')
    return t.f


def load():
    m = pd.read_csv(HERE.parents[1]/'krug_36/MANIFEST.csv')
    c = pd.read_parquet(CAL,columns=['ticker','date','rv'],filters=year('date'))
    rows,panels = [],{}
    for h in COUNT:
        p = calendar(c,h)
        keys = None
        for k,name in NAMES.items():
            path = SRC/f'{name}_T2019_h{h}.parquet'
            want = m.loc[(m.period=='T2019')&(m.h==h)&(m.path==str(path)),'sha256'].item()
            if sha(path)!=want:
                raise ValueError('SHA')
            t = pd.read_parquet(path,columns=KEY+['f','rol','step'],
                                filters=[('rol','==','val2018')]+year('date')+year('tp'))
            original = t[KEY].sort_values(KEY[:2]).reset_index(drop=True)
            if keys is not None:
                pd.testing.assert_frame_equal(original,keys,check_exact=True)
            keys = original
            p[k] = validate(t,p[KEY],h)
            rows.append(dict(h=h,name=path.name,sha256=want,n=len(t),valid=len(p)))
        panels[h] = p
    return rows,panels


def main():
    if sys.argv[1:]!=['--admitted-val2018'] or OUT.exists() or CACHE.exists():
        raise SystemExit('missing admission or existing output')
    branch = subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    if branch!='gl3-v-gibrid' or ROOT.name!='PhD_Vol_trading_gl3v_gibrid':
        raise ValueError('worktree')
    card = subprocess.check_output(['git','show','b3d7573b2:'+str((HERE/'R2.md').relative_to(ROOT))],cwd=ROOT)
    if card!=(HERE/'R2.md').read_bytes() or json.loads(ADMIT.read_text())['status']!='PASS_VAL2018_OFFLINE':
        raise ValueError('approval')
    subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','test_r2.py'],
                    cwd=HERE,check=True)
    rows,panels = load()
    OUT.mkdir()
    CACHE.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(OUT/'input.csv',index=False)
    summary,calibration = [],[]
    for h,p in panels.items():
        b = estimate(p)
        b.to_parquet(CACHE/f'h{h}.parquet',index=False)
        s,c = metrics(b,h)
        summary.extend(s)
        calibration.extend(c)
    s = pd.DataFrame(summary)
    registry = []
    for (h,rule),a in s.groupby(['h','rule']):
        gain = a.loc[a.period=='all','gain'].item()
        nq = int(a.loc[a.period!='all','gain'].gt(0).sum())
        registry.append(dict(h=h,rule=rule,period='val2018',gain=gain,
                             positive_quarters=nq,passed=gain>0 and nq>=2))
    for name,value in [('summary',s),('calibration',calibration),('registry',registry)]:
        pd.DataFrame(value).to_csv(OUT/f'{name}.csv',index=False)
    files = sorted([*OUT.glob('*.csv'),*CACHE.glob('*.parquet'),ADMIT,HERE/'R2.md',
                    HERE/'run_r2.py',HERE/'switch_r2.py',HERE/'test_r2.py'])
    pd.DataFrame([dict(file=f.relative_to(ROOT),sha256=sha(f)) for f in files]).to_csv(
        OUT/'manifest.csv',index=False)


if __name__=='__main__':
    main()
