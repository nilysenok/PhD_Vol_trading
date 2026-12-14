from pathlib import Path
import pandas as pd
from itertools import product
r=Path(__file__).resolve().parents[1]
v=pd.read_csv(r/'early_544/transfer.csv')
names=['branch','h','k']
assert len(v)==18 and set(zip(*(v[x] for x in names)))==set(product(('full','T2019'),(1,5,22),(5,22,63)))
n=pd.read_csv(r/'early_544/validation.csv')
outer=n.loc[n.block.isin(['2016','2018'])]
assert ((outer.block.eq('2016')&outer.branch.eq('full'))|(outer.block.eq('2018')&outer.branch.eq('T2019'))).all()
joined=outer.merge(v,on=names,validate='1:1')
assert len(joined)==18 and ((joined.model-joined.own).abs()<1e-14).all()
assert (joined.n_x==joined.n_y).all()
u=pd.read_csv(r/'krug_544/POPYTKI_k544.csv')
o=pd.read_csv(r/'krug_544/OTKRYTIYA_k544.csv')
assert len(o)==18 and len(u)==36
assert o.groupby('period').size().to_dict()=={'full':9,'T2019':9}
assert o.groupby('period').pravilo.nunique().eq(3).all()
assert set(u.pravilo)==set(o.pravilo)=={f'H544_P{k}' for k in (5,22,63)}
assert v.other.notna().all()
print('PASS',len(u),'main evaluation attempts +',len(v),'additional early controls =',len(u)+len(v),'attempts')
print('PASS 9 additional controls per validation year, no additional full/T2019 openings')
