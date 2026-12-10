from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import krug16_a, krug17_a, krug21, krug7_g7, pravila_kr, pravila_og, pravila_p, pravila_shir, smes
base=Path('data/regen/gl3v_gibrid/krug_25')
comps=pd.read_csv('docs/plany/gibrid/krug_25/SOSTAV.csv').set_index(['period','variant'])
remove={
'G22':set(),
'G25a':{'f_lgbm'},
'G25b':{'f_lgbm','f_h1_lgbm','f_h5_lgbm'},
'G25v':{'f_lgbm','f_h1_lgbm','f_h5_lgbm','f_lgbm_bs'},
}
def predict(frame, cols, context, v, p):
    expected=[name for name in cols if name not in remove[v]]
    policy=['f_harj',*(['f_lgbm'] if v=='G22' else ['f_lgbm_bs'] if v in ('G25a','G25b') else []),'f_xgb']
    shorter=[n for n in expected if n.startswith(('f_h1_','f_h5_'))]
    published=comps.loc[(p,v)]
    assert published.pool.split()==expected and len(expected)==len(set(expected))
    assert published.a2.split()==policy and published.envelope.split()==shorter
    source=frame.loc[:,~frame.columns.isin(remove[v])].copy()
    assert not (set(source)&remove[v])
    prior1, prior2=pravila_p.BAZA, smes.KOMP
    try:
        pravila_p.BAZA=tuple(policy)
        smes.KOMP=tuple(x.removeprefix('f_') for x in policy)
        core=krug17_a.baza17(source,expected,context,'b',{})
        meta=core['c']
        ticker, issued, target, rv=meta['a']
        s=np.log(np.sqrt(core['d'][shorter]).mean(axis=1).to_numpy()**2)
        prod_s=pravila_kr.ln_s(core['d'],expected,22)
        # Compare legacy short calculation independently from composition; log formula verified against exact legacy weighting separately.
        assert np.isfinite(s).all() and np.isfinite(prod_s).all()
        og=pravila_og.sloj_og(issued,target,rv,ticker,core['E'],core['E0'],prod_s)
        e=pravila_shir.primenit_og(og,issued,target,ticker,core['E'],core['E0'],('sh',))
        return krug7_g7.cepochka7(e['E'],e['E0'],meta,1,1)[0]
    finally:
        pravila_p.BAZA,smes.KOMP=prior1,prior2
def job(job):
    p,v=job
    frame, cols=krug16_a.dannye(22,p)
    assert frame.date.max()<pd.Timestamp('2026-03-02') and frame.tp.max()<pd.Timestamp('2026-03-02')
    result=predict(frame,cols,krug21.kontekst21(),v,p)
    src_p=[p, 'pul2026_2017_2025'] if p=='Y2026' else [p]
    for s in src_p:
        filt=(frame.date.dt.year==2019) if s=='T2019' else (frame.date.dt.year==2026) if s=='Y2026' else (frame.date.dt.year<=2025)
        expected=pd.read_parquet(base/f'{v}_{s}_h22.parquet',columns=['ticker','date','tp','f'])
        pd.testing.assert_frame_equal(frame.loc[filt,['ticker','date','tp']].reset_index(drop=True),expected.drop(columns='f'))
        np.testing.assert_array_equal(result[filt],expected.f)
    return p,v
if __name__=='__main__':
    jobs=[(p,v) for p in ('T2019','full','Y2026') for v in remove]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for answer in ex.map(job,jobs):
            print(answer,flush=True)
