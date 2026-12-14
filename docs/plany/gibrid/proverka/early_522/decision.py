from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
outer=val[val.block.isin(['2016','2018'])].set_index(['h','k','block'])
for (k,h),d in val.groupby(['k','h']):
    accept=True
    for branch,x in d.groupby('branch'):
        better=(x.model<x.control)&(x.model<x.v0)
        inner=x.block.str.contains('Q')
        accept &= bool(better[~inner].item() and better[inner].mean()>.5)
    if k==63:
        accept &= all(outer.loc[(h,63,t),'model']<outer.loc[(h,5,t),'model'] for t in ('2016','2018'))
    assert not accept
for t in ('2016','2018'):
    a=outer.loc[(22,5,t)]
    b=outer.loc[(5,63,t)]
    assert a.model<a.v0 and b.model<b.control
    if t=='2016': assert round(b.model-b.v0,6)==0.003386
    if t=='2018': assert round(a.model-a.control,6)==0.002415
print('PASS K525 p.20 no admitted pair, both reported margins verified')
