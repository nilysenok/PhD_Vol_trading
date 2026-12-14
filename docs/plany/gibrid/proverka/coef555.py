"""K558. Match every reported cold start and active KKT result to own pass."""
import pandas as pd
import numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
src=root/'proverka'
key=['cut','h','ticker','model']
slots=['b'+str(i) for i in range(19)]
def read(path):return pd.read_csv(path,float_precision='round_trip')
def table(f):return f.set_index(key,verify_integrity=True).sort_index()
p=table(read(root/'deep_555/COEF.csv'))
early=table(read(root/'early_555/COEF.csv'))
L=pd.concat([read(src/'early_555/coef.csv'),read(src/'COEF_555.csv')],ignore_index=True)
own=table(L.drop_duplicates(key))
p_early=p.reindex(early.index)
if p.index.intersection(early.index).size:
    common=p.index.intersection(early.index)
    pd.testing.assert_frame_equal(p.loc[common],early.loc[common],check_exact=True,check_dtype=False)
a=table(pd.concat([p.reset_index(),early.reset_index()]).drop_duplicates(key))
pd.testing.assert_index_equal(a.index,own.index)
np.testing.assert_array_equal(a.n,own.n)
np.testing.assert_array_equal(a[slots].isna(),own[slots].isna())
for orig in (a,own):
    assert orig.loc[orig.n.lt(22),['pg',*slots]].isna().all().all()
    active=orig.loc[orig.n.ge(22)]
    assert active.pg.between(0,1e-9).all()
    assert np.abs(active[slots].fillna(0).to_numpy()).max()<=1
cert=pd.concat([read(src/"early_replay_555/cert.csv"),read(src/"KKT_555.csv")],ignore_index=True)
pd.testing.assert_index_equal(table(cert.drop_duplicates(key)).index,active.index)
assert cert[['pg','reported','checked']].le(1e-9).all().all()
print('PASS total',len(a),'active',len(active),'cold',len(a)-len(active),'certified with repeats',len(cert))
print(cert[['pg','reported','checked','maxdiff']].max())
print('max coefficient gap',np.nanmax(np.abs(a[slots].to_numpy()-own[slots].to_numpy())))
rows=read(src/'COVER_555.csv')
assert not rows.duplicated(['period','h','date','ticker']).any()
print('active h rows, unique dates, tickers')
print(rows.groupby(['period','h']).agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique'),first=('date','min'),last=('date','max')))
print('union',rows.groupby('period').agg(rows=('ticker','size'),dates=('date','nunique'),names=('ticker','nunique')))
print('cross-section',rows.groupby(['period','h','date']).size().groupby(level=[0,1]).agg(['min','max']))
per=rows.assign(quarter=pd.to_datetime(rows.date).dt.to_period('Q').astype(str))
grouped=per.groupby(['period','h','quarter','cut']).agg(active=('date','size'),dates=('date','nunique'),names=('ticker','nunique'))
q=read(src/'SUPPORT_555.csv').set_index(['period','h','quarter','cut']).sort_index()
pd.testing.assert_frame_equal(grouped.reindex(q.index,fill_value=0),q[['active','dates','names']])
print('PASS independent effective masks and coverage')
