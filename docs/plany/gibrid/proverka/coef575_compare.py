"""K578 full component precision plus exact cell counts."""
import compare575 as audit
import pandas as pd
import numpy as np
R=audit.ROOT
if __name__=='__main__':
    audit.coef(R/'proverka/COEF_575.csv')
    a=pd.concat([audit.read(R/'proverka/COEF_575.csv'),audit.read(R/'proverka/early_575/coef.csv')],ignore_index=True)
    key=audit.COEFF
    a=a.drop_duplicates(key).set_index(key)
    b=audit.read(R/'deep_575/COEF.csv').set_index(key);b=b[b.active]
    a=a.loc[b.index]
    np.testing.assert_array_equal(a[['b0','b1']],b[['b0','b1']])
    np.testing.assert_array_equal(a[['b0','b1']].sum(axis=1),a.available)
    print('PASS575 two cell counts exactly and sum equals support:',len(a),'rows')
