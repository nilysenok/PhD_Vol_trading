"""K576 full component precision plus exact cell counts."""
import compare573 as audit
import pandas as pd
import numpy as np
R=audit.ROOT
if __name__=='__main__':
    audit.coef(R/'proverka/COEF_573.csv')
    a=pd.concat([audit.read(R/'proverka/COEF_573.csv'),audit.read(R/'proverka/early_573/coef.csv')],ignore_index=True)
    key=audit.COEFF
    a=a.drop_duplicates(key).set_index(key)
    b=audit.read(R/'deep_573/COEF.csv').set_index(key);b=b[b.active]
    a=a.loc[b.index]
    np.testing.assert_array_equal(a[['b1','b2','b3','b4']],b[['b1','b2','b3','b4']])
    np.testing.assert_array_equal(a[['b1','b2','b3','b4']].sum(axis=1),a.available)
    print('PASS573 four cell counts exactly and sum equals support:',len(a),'rows')
