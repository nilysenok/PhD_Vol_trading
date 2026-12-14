from pathlib import Path
import pandas as pd

p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
diag=pd.read_csv(p/'diagnostics.csv')
for year,b,n,missing,fd,fc in [('2016','full',12376,1768,.004406,.011341),('2018','T2019',12478,1836,.002142,.018852)]:
    v=val.loc[val.block.eq(year)]
    assert len(v)==9
    if year=='2018':
        assert (v.model>v.control).all()
    z=v.query('k==63 and h==22').iloc[0]
    assert round(z.diagonal-z.model,6)==fd
    assert round(z.model-z.control,6)==fc
    for k in (5,22,63):
        d=diag[(diag.branch==b)&(diag.k==k)]
        assert d.n.sum()==n and n-d.available.sum()==missing
print('PASS annual gaps and missing RVI exact, all nine behind C in 2018')
