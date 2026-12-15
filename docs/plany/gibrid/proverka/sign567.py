"""K570 verification of null actions across all registered models."""
from compare567 import ROOT, OUT, read, COEFF
import pandas as pd
import numpy as np
x=pd.concat([read(OUT/'coef.csv'),read(OUT.parent/'COEF_567.csv')]).drop_duplicates(COEFF).set_index(COEFF).sort_index()
y=read(ROOT/'deep_567/COEF.csv')
b=y[y.active].set_index(COEFF,verify_integrity=True).sort_index()
pd.testing.assert_index_equal(x.index,b.index)
for k,j in [(5,12),(22,12),(63,15)]:
    rows=(x.index.get_level_values('model')!='V')&(x.index.get_level_values('k')==k)
    a=x.loc[rows,f'b{j}']
    d=b.loc[rows,f'b{j}']
    assert np.isfinite(a).all() and (a.abs()<=1).all()
    assert ((a==0)|(a.abs()>1.e-12)).all()
    np.testing.assert_array_equal(np.sign(a),np.sign(d))
    print('k',k,'count',len(a),'zero',a.eq(0).sum(),'stable sign',len(a))
