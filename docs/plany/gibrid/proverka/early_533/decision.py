from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
ev=pd.read_csv(p/'events.csv')
assert (ev.brier>ev.brier0).all()
assert (ev.mae63<ev.mae22).all()
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
        if k==63:
            p22=val[(val.h==h)&(val.branch==branch)&(val.k==22)].set_index('block').model
            both=better&(a.model<a.block.map(p22))
            print(branch,h,'P63 beyond P22, D, C',both[~block].item(),both[block].sum(),block.sum())
    assert not passed
print('PASS K536 p.20 no admitted pair, six Brier losses, lower event MAE with P63 than P22 on six')
for year,d in [('2016',.035135),('2018',-.021890)]:
    z=val.query('block==@year and h==22 and k==5').iloc[0]
    assert round(z.model-z.control,6)==d
    u=val[(val.block==year)&(val.h!=22)&(val.k!=63)]
    assert len(u)==4 and (u.model<u.control).all() and (u.model<u.diagonal).all()
for _,u in val[val.block.str.startswith('2015Q')].groupby(['branch','h','k']):
    assert ((u.model<u.control)&(u.model<u.diagonal)).sum()<=2
print('PASS K536 annual margins and 2015 blocks')
