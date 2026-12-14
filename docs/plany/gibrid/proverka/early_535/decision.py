from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
dec=pd.read_csv(p/'decomposition.csv').set_index(['branch','h','rule'])
for year,b,d in [('2016','full',-.000315),('2018','T2019',.000999)]:
    z=val.query('block==@year and h==22 and k==5').iloc[0]
    assert round(z.model-z.control,6)==d
    a=dec.loc[(b,22,'P5')]-dec.loc[(b,22,'C')]
    assert round(a.total,6)==d
    print(year,'P5 h22 vs C',a.to_dict(),'I-C',z.diagonal-z.control)
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
    assert not passed
print('PASS K538 p.20 no admitted pair, h22 annual differences')
