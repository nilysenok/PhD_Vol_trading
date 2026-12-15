"""K579 early T versus independently reconstructed 575 P5, parameter level."""
from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).parent
read=lambda f:pd.read_csv(f,float_precision='round_trip')
keys=['cut','h','ticker']
a=read(p/'early_576/coef.csv').query("model=='T'")
b=read(p/'early_575/coef.csv').query("model=='P' and k==5").drop_duplicates(keys).set_index(keys)
rows=[]
for k in (5,22,63):
 c=a[a.k==k].drop_duplicates(keys).set_index(keys).sort_index();prior=b.reindex(c.index)
 assert prior.index.equals(c.index)
 np.testing.assert_array_equal(c[['b0','b1']],prior[['b0','b1']])
 np.testing.assert_allclose(c[['b14','b15']].to_numpy(),prior[['b3','b4']].to_numpy(),rtol=0,atol=1e-12)
 rows.append(dict(k=k,systems=len(c),maxdiff=float(abs(c[['b14','b15']].to_numpy()-prior[['b3','b4']].to_numpy()).max())))
pd.DataFrame(rows).to_csv(p/'CONTROL_576.csv',index=False,mode='x')
print('PASS all early T equal 575 P5 cell multipliers',rows)
