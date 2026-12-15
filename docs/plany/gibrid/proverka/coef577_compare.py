"""K580 strict full COEF and structural identities, no forecasts created."""
import compare577 as audit
import pandas as pd
import numpy as np
R=audit.ROOT
if __name__=='__main__':
    audit.coef(R/'proverka/COEF_577.csv')
    own=pd.concat([audit.read(R/'proverka/COEF_577.csv'),audit.read(R/'proverka/early_577/coef.csv')],ignore_index=True).drop_duplicates(audit.COEFF)
    other=audit.read(R/'deep_577/COEF.csv');other=other[other.active]
    a=own.set_index(audit.COEFF).loc[other.set_index(audit.COEFF).index];b=other.set_index(audit.COEFF)
    np.testing.assert_array_equal(a[[f'b{i}' for i in range(5)]],b[[f'b{i}' for i in range(5)]])
    np.testing.assert_array_equal(a.b1,np.floor(a.b0/2));np.testing.assert_array_equal(a.b2,a.b3+a.b4)
    for key,g in own.groupby(['cut','h','k','ticker']):
        g=g.set_index('model');np.testing.assert_array_equal(g.loc['P',[f'b{i}' for i in range(12)]],g.loc['V',[f'b{i}' for i in range(12)]])
        np.testing.assert_array_equal(g.loc['P',[f'b{i}' for i in range(12)]],g.loc['T',[f'b{i}' for i in range(12)]])
    for key,g in own.groupby(['cut','h','k','model']):
        if g.b6.gt(0).any():
            assert len(g)==17
            np.testing.assert_allclose(g.b8.mean(),0,rtol=0,atol=1e-14)
            np.testing.assert_allclose(g.b12.sum(),0,rtol=0,atol=1e-12)
        assert g.b13.nunique()==1
        np.testing.assert_allclose(g[['b14','b15']].mean(),1,rtol=0,atol=1e-14)
        assert (g[['b14','b15']]>=.5-1e-14).all().all()
    v=own[own.model.eq('V')]
    np.testing.assert_array_equal(v[['b12','b16']],0);np.testing.assert_array_equal(v[['b13','b14','b15']],1)
    print('PASS577 exact L/half/gap/regime counts; shared metadata; centered exposures/updates; common cap; V=F')
