"""Independent frozen 2026 continuation; H38 carries its own history."""
from pathlib import Path
import hashlib
import re
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('a38',Path(__file__).with_name('krug38.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def future(h):
    root=a.a.SOURCE.parent/'ryady_2026'
    expected=dict(re.findall(r'(HARJ_\S+\.parquet) — ([0-9a-f]{64})',(root/'README.md').read_text()))
    rows=[]
    for name in a.a.NAMES:
        path=root/f'HARJ_{name}_Y2026_h{h}.parquet'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected[path.name]
        rows.append(pd.read_parquet(path))
    p,q=rows;pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],q[['ticker','date','tp','rv']])
    return p.assign(A=p.f,B=q.f,f_harj=q.f).loc[lambda p:p.rv.gt(0)]


def audit(n):
    root=Path('docs/plany/gibrid')/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    score=pd.read_csv(root/'EXTENDED.csv').set_index(['h','pravilo'])
    dm=pd.read_csv(root/'EXTENDED_DM.csv').set_index(['h','pravilo'])
    checked=0;pvalues={}
    for h in (1,5,22):
        y=future(h)
        if n==36:p=a.a.load('full',h)
        else:
            p=a.inputs('full',h)
            path=a.LG/'data/regen/gl3v_lgbm/nh/ryady/ryady_2026'/f'LGBM_NH_Y2026_h{h}.parquet'
            hashes={Path(ln.split()[1]).name:ln.split()[0] for ln in (a.LG/'docs/plany/lgbm/nh/ryady/SHA256SUMS.txt').read_text().splitlines() if len(ln.split())==2}
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[path.name]
            lg=pd.read_parquet(path).loc[lambda p:p.rv.gt(0)].sort_values(['ticker','date']).reset_index(drop=True)
            y=y.sort_values(['ticker','date']).reset_index(drop=True)
            pd.testing.assert_frame_equal(y[['ticker','date','tp','rv']],lg[['ticker','date','tp','rv']],check_dtype=False)
            y=y.assign(A=(y.A+y.B)/2,B=lg.f)
        p=pd.concat([p,y],ignore_index=True).sort_values(['ticker','date']).reset_index(drop=True)
        assert p.date.max()<=pd.Timestamp('2026-02-03') and p.tp.max()<=pd.Timestamp('2026-02-03')
        assert not p.duplicated(['ticker','date']).any()
        rules=['U'] if n==36 else (['U','L','G'] if n==37 else ['SIGN','TAIL','CROSS'])
        for rule in rules:
            name='H36' if n==36 else f'H{n}_{rule}'
            p[name]=a.a.mixtures(p)[rule] if n!=38 else a.prediction(p,rule)
            saved=pd.read_parquet(data/f'{name}_extended_h{h}.parquet')
            np.testing.assert_allclose(p[name],saved[name],rtol=1e-12,atol=1e-14);checked+=len(p)
            np.testing.assert_allclose(a.old.qlike(p,name),score.loc[(h,name),'m17'],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose([np.sqrt(np.mean((p[name]-p.rv)**2)),np.mean(abs(p[name]-p.rv))],score.loc[(h,name),['rmse','mae']],rtol=1e-12,atol=1e-14)
            pvalues[h,name]=a.old.pvalue(p,name,h)
            np.testing.assert_allclose(pvalues[h,name],dm.loc[(h,name),'p2'],rtol=1e-10,atol=1e-14)
    for name in set(name for h,name in pvalues):
        keys=[(h,name) for h in (1,5,22)]
        np.testing.assert_allclose(a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,'p2_holm3'] for k in keys],rtol=1e-10,atol=1e-14)
    print(n,checked,'extended forecasts, own 2026 hashes, metrics and DM/Holm3: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [36,37,38]:audit(n)
