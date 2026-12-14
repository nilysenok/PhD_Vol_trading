"""Independent diagnostic coverage, no candidate selection or new forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[4]
DATA=ROOT/'data/regen/gl3v_gibrid'


def coverage(p,name):
    x=p[['x1','x2','x3']].to_numpy()!=0
    nonzero=x.any(axis=1);prior=np.zeros(len(p),dtype=bool)
    for ticker,ix in p.groupby('ticker',sort=False).indices.items():
        part=p.iloc[ix]
        for j in range(3):
            target=part.loc[x[ix,j],'tp']
            if len(target):prior[ix]|=x[ix,j] & part.date.gt(target.min()).to_numpy()
    changed=p[name].ne(p.H152_P22).to_numpy() & p.B.abs().gt(1e-12).to_numpy()
    ratio=p.rv/p[name];loss=ratio-1-np.log(ratio)
    ratio0=p.rv/p.H152_P22;loss0=ratio0-1-np.log(ratio0)
    delta=loss-loss0
    def m17(v):return pd.Series(np.asarray(v)).groupby(p.ticker.to_numpy()).mean().mean()
    return dict(n=len(p),nonzero=int(nonzero.sum()),papers=int(p.loc[nonzero,'ticker'].nunique()),
       mature=int(prior.sum()),changed=int(changed.sum()),delta=float(m17(delta)),
       delta_changed=float(m17(np.where(changed,delta,0.))),
       delta_other=float(m17(np.where(changed,0.,delta))))


def collect():
    output=[]
    for n in range(273,282):
        for period in ('full','T2019','extended'):
            for h in (1,5,22):
                inputs=None
                for k in (5,22,63):
                    name=f'H{n}_P{k}'
                    p=pd.read_parquet(DATA/f'krug_{n}/{name}_{period}_h{h}.parquet',columns=['ticker','date','tp','rv','H152_P22','B','x1','x2','x3',name])
                    assert p.date.le('2026-02-03').all() and p.tp.le('2026-02-03').all()
                    if inputs is None:inputs=p[['ticker','date','tp','x1','x2','x3']].copy()
                    else:pd.testing.assert_frame_equal(inputs,p[['ticker','date','tp','x1','x2','x3']],check_exact=True)
                    output.append(dict(krug=n,period=period,h=h,k=k,**coverage(p,name)))
    return pd.DataFrame(output)


if __name__=='__main__':
    independent=collect()
    independent.to_csv(Path(__file__).with_name('COVERAGE_273_281_INDEPENDENT.csv'),index=False)
    independent['rule']=['H%d_P%d'%(n,k) for n,k in zip(independent.krug,independent.k)]
    expected=pd.read_csv(ROOT/'docs/plany/gibrid/COVERAGE_273_281.csv')
    assert len(expected)==len(independent)==243
    joined=expected.merge(independent,on=['rule','period','h'],validate='one_to_one',suffixes=('_stored','_own'))
    for stored,own in [('rows','n'),('signals','nonzero'),('papers_stored','papers_own'),('with_history','mature'),('changed_stored','changed_own')]:
        np.testing.assert_array_equal(joined[stored],joined[own])
    np.testing.assert_allclose(joined.delta_stored,joined.delta_own,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(joined.part,joined.delta_changed,rtol=1e-10,atol=1e-14)
    np.testing.assert_allclose(joined.delta_own,joined.delta_changed+joined.delta_other,rtol=1e-12,atol=1e-14)
    print('PASS 243 rows; all three x identical across k; strict tp<t per active coordinate')
    print('PASS rows, signals, papers, prior same-paper coordinate, changed, all-row M17 and changed-row contribution')
    print('Maximum residual contribution outside threshold',float(joined.delta_other.abs().max()))
