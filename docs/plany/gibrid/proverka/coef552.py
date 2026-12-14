"""Certify all 45 registered cuts from independent early and final KKT checks."""
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
KEY=['cut','h','ticker'];B=[f'b{j}' for j in range(8)]

def unique(frame):
    for key,g in frame.groupby(KEY):
        for c in ['n_a','n_s',*B,'pg']:
            np.testing.assert_allclose(g[c],g[c].iloc[0],rtol=1e-12,atol=1e-14,equal_nan=True,err_msg=str((key,c)))
    return frame.drop_duplicates(KEY).set_index(KEY).sort_index()


def main():
    early=pd.read_csv(ROOT/'proverka/early_552/COEF.csv',float_precision='round_trip')
    final=pd.read_csv(ROOT/'proverka/COEF_552.csv',float_precision='round_trip')
    own=unique(pd.concat([early,final],ignore_index=True))
    primary=pd.read_csv(ROOT/'deep_552/COEF.csv',float_precision='round_trip').set_index(KEY).sort_index()
    pd.testing.assert_index_equal(own.index,primary.index)
    np.testing.assert_array_equal(own[['n_a','n_s']],primary[['n_a','n_s']])
    np.testing.assert_array_equal(own[B].isna(),primary[B].isna())
    cold=primary.n_a.lt(22)|primary.n_s.lt(22)
    assert primary.loc[cold,B+['pg']].isna().all().all()
    assert np.isfinite(primary.loc[~cold,B]).all().all() and primary.loc[~cold,B].abs().le(1).all().all()
    old=pd.read_csv(ROOT/'early_552/COEF.csv',float_precision='round_trip').set_index(KEY).sort_index()
    common=primary.reindex(old.index)
    # Earlier coefficients independently certified in the early stage must be the same frozen solution.
    np.testing.assert_array_equal(old[B+['pg','n_a','n_s']],common[B+['pg','n_a','n_s']])
    fit=pd.concat([pd.read_csv(ROOT/'proverka/early_552/FIT_AUDIT.csv'),pd.read_csv(ROOT/'proverka/FIT_AUDIT_552.csv')],ignore_index=True)
    covered=fit.drop_duplicates(KEY).set_index(KEY).sort_index()
    pd.testing.assert_index_equal(covered.index,primary.loc[~cold].index)
    assert np.isfinite(fit.stored_pg_independent).all()
    assert fit.pg.le(1e-9).all() and fit.stored_pg_independent.le(1e-9).all()
    assert fit[['qr','qr_equal','qr_normal']].le(1e-10).all().all()
    assert len(primary)==2295 and primary.reset_index().cut.nunique()==45
    print('PASS 2295 keys,45 cuts; cold',cold.sum(),'warm',len(covered),'all frozen solutions independently KKT-certified, including8 cuts outside final query updates')
    print('max own KKT',fit.pg.max(),'primary KKT',fit.stored_pg_independent.max(),'beta distance',fit.max_beta_difference.max(),'QR scaled residual',fit[['qr','qr_equal','qr_normal']].to_numpy().max())

if __name__=='__main__':main()
