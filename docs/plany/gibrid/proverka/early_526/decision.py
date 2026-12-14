from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
for year,c,d in [('2016',.000364,.000030),('2018',.000047,.000023)]:
    z=val.query('block==@year and h==22 and k==22').iloc[0]
    assert round(z.control-z.model,6)==c and round(z.model-z.diagonal,6)==d
for (h,k),x in val.groupby(['h','k']):
    passed=True
    for branch,a in x.groupby('branch'):
        better=(a.model<a.control)&(a.model<a.diagonal)
        block=a.block.str.contains('Q')
        passed &= bool(better[~block].item() and better[block].mean()>.5)
    assert not passed
print('PASS K529 p.20 no admitted pair, four margins confirmed')
