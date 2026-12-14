from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
val=pd.read_csv(p/'validation.csv')
outer=val[val.block.isin(['2016','2018'])]
z=outer[outer.h==22]
print(z[['h','k','block','control','diagonal','model']])
assert len(z)==6 and (z.model>z.control).all() and (z.model>z.diagonal).all()
y=outer[outer.block.eq('2018')]
assert ((y.model>y.control)|(y.model>y.diagonal)).all()
print('PASS K540 p.20 no admitted pair, h22 annual comparisons')
