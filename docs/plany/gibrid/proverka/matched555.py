from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
def scores(n):
    v=pd.read_csv(root/f'krug_{n}/REZ.csv')
    v['k']=v.pravilo.str.extract(r'_P(\d+)$').astype(int)
    return v.set_index(['period','h','k'],verify_integrity=True).sort_index()
y=scores(555)
x=scores(554).xs(63,level='k').reindex(y.index.droplevel('k'))
x.index=y.index
pd.testing.assert_index_equal(x.index,y.index)
np.testing.assert_array_equal(x.n,y.n)
diff=y.m17-x.m17
assert len(diff)==36 and diff.notna().all()
print('M17 555 minus H554_P63 by period,h,k')
print(diff.unstack('k').to_string(float_format=lambda z:f'{z:+.10f}'))
from deep_round_audit import DATA
from compact519 import read

for (period,h,k),v in diff.items():
    label='full' if period=='full_bez2022' else period
    frames=[]
    for n in (554,555):
        name=f'H{n}_P{k}' if n==555 else 'H554_P63'
        a=read(DATA/f'krug_{n}/{name}_{label}_h{h}.parquet')
        frames.append(a[['ticker','date','tp','rv',name]].rename(columns={name:'forecast'}))
    rows,other=frames
    pd.testing.assert_frame_equal(rows.iloc[:,:4],other.iloc[:,:4],check_exact=True)
    f,g=rows.forecast.to_numpy(),other.forecast.to_numpy()
    u=(g-f)/f
    d=np.log1p(u)-(rows.rv.to_numpy()/g)*u
    ok=rows.date.dt.year.ne(2022) if period=='full_bez2022' else rows.date.notna()
    actual=pd.Series(d,index=rows.index).loc[ok].groupby(rows.loc[ok].ticker).mean().mean()
    assert abs(actual-v)<1e-14,(period,h,k,actual,v)
    if h==22:print('direct',period,h,k,actual)
print('PASS 36 QLIKE increments by direct log1p identity')
