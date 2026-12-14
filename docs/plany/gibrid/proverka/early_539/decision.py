from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
outer=val[val.block.isin(['2016','2018'])]
z=outer[outer.h==22]
print(z[['h','k','block','control','diagonal','model']])
assert len(z)==6 and (z.model>z.control)[z.block=='2016'].all()
assert (z.model<z.control)[z.block=='2018'].all() and (z.model<z.diagonal)[z.block=='2018'].all()
assert (z.diagonal-z.model)[z.k==5].round(6).tolist()==[.000460,.000034]
t=pd.read_csv(p/'transitions.csv')
s=t.query('h==22 and branch=="full"')
assert len(s)==3 and (s.brier>s.brier0).all()
print('PASS K542 p.20 h22 annual comparisons and Brier direction')
