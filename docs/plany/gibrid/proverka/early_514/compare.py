"""Early validation of K517, no new candidate comparisons."""
from pathlib import Path
import pandas as pd
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
keys=['branch','block','h','k']
own=pd.read_csv(OUT/'validation.csv').set_index(keys).sort_index()
other=pd.read_csv(ROOT/'early_514/validation.csv').set_index(keys).sort_index()
pd.testing.assert_index_equal(own.index,other.index)
for col in ('n','names','zeros'):
    np.testing.assert_array_equal(own[col],other[col])
for col in ('base','control','model','delta'):
    diff=abs(own[col]-other[col])
    print(col,diff.max(),diff.idxmax())
    np.testing.assert_allclose(own[col],other[col],rtol=1e-12,atol=1e-14)
print('PASS',len(own),'rows, including early proxy only for P5')
