from pathlib import Path
import pandas as pd

p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
for h,x in val[val.k==5].groupby('h'):
    ok=True
    for branch,a in x.groupby('branch'):
        better=a.diagonal<a.control
        block=a.block.str.contains('Q')
        print(h,branch,'I vs C',better[~block].item(),better[block].sum(),block.sum())
        ok &= bool(better[~block].item() and better[block].mean()>.5)
    print(h,'I passes both',ok)
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
    assert not passed
print('PASS K531 p.20 no admitted pair')
z=val[val.block.isin(['2016','2018'])]
assert (z[z.k==5].model>z[z.k==5].control).all()
assert (z[z.k==63].model>z[z.k==63].diagonal).all()
d=pd.read_csv(p/'decomposition.csv').query('h==22').set_index(['branch','rule'])
for b,t,m in [('full',-.035892,-.034984),('T2019',.020442,.019144)]:
    delta=d.loc[(b,'P22')]-d.loc[(b,'C')]
    assert round(delta.market,6)==m and round(delta.total,6)==t
print('PASS decomposition P22 vs C and external claims P5, P63')
