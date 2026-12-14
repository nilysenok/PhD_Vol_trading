from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
dec=pd.read_csv(p/'decomposition.csv').set_index(['branch','h','rule'])
diag=pd.read_csv(p/'diagnostics.csv')
for year,b,d in [('2016','full',.000179),('2018','T2019',.000134)]:
    z=val.query('block==@year and h==22 and k==63').iloc[0]
    assert round(z.diagonal-z.model,6)==d
    if year=='2016':assert round(z.model-z.control,6)==.002987
    x=val.query('block==@year and h==5 and k==22').iloc[0]
    assert x.control<x.model<x.diagonal
    t=dec.loc[(b,22,'P22')]-dec.loc[(b,22,'I')]
    if year=='2018':
        assert round(t.total,6)==-.000223 and t.market>0 and t.personal<0
    for k in (5,22,63):
        available=diag.query('branch==@b and k==@k and h==22').available.sum()
        count=val.query('block==@year and k==@k and h==22').n.item()
        print('h22',year,k,available,count)
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
        if h==22 and k==22:assert better[block].sum()==int(branch=='T2019')
    assert not passed
print('PASS K533 p.20 no admitted pair, four margins confirmed')
