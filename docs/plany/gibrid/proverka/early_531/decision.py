from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
dec=pd.read_csv(p/'decomposition.csv').set_index(['branch','h','rule'])
for year,b,d in [('2016','full',-.000203),('2018','T2019',.003836)]:
    z=val.query('block==@year and h==22 and k==5').iloc[0]
    assert round(z.diagonal-z.model,6)==d
    assert round(dec.loc[(b,22,'I'),'total']-dec.loc[(b,22,'P5'),'total'],6)==d
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
        if h==5 and k in (22,63):
            assert better[~block].item()==(k==22)
            assert better[block].sum()=={22:[1,3],63:[4,8]}[k][int(branch=='T2019')]
    assert not passed
print('PASS K534 p.20 no admitted pair, h22 annual gaps and h5 quarters verified')
