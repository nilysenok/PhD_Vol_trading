from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_552'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_552')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','n_a','n_s','short','day','up','down','high','rows','p5','p22','p63'):
            np.testing.assert_array_equal(a[col],b[col],err_msg=col)
        else:
            print(name,col,'max',abs(a[col]-b[col]).max())
            np.testing.assert_allclose(a[col],b[col],rtol=1e-12,atol=1e-14)
    print('PASS',len(a),name)
    return a.reset_index()


if __name__=='__main__':
    d=audit('validation',['branch','block','h','k'])
    z=audit('diagnostics',['branch','h','ticker','k'])
    assert len(d)==162 and len(z)==306
    assert len(audit('decomposition',['branch','h','rule']))==30

    assert len(audit('unbounded',['branch','block','h','k']))==162
    assert len(audit('ray',['branch','h']))==6
    current=d.set_index(['branch','block','h','k']).sort_index()
    previous=pd.read_csv(ROOT/'proverka/early_549/validation.csv').set_index(['branch','block','h','k']).reindex(current.index)
    for c in ['control','v0']:
        np.testing.assert_allclose(current[c],previous[c],rtol=1e-12,atol=1e-14)
    unbounded=pd.read_csv(OUT/'unbounded.csv').set_index(['branch','block','h','k']).sort_index()
    narrow=unbounded.xs(5,level='k').loss
    prior=previous.xs(5,level='k').diagonal
    np.testing.assert_allclose(narrow,prior,rtol=1e-12,atol=1e-14)
    print('PASS162 D and constant controls and54 narrow controls retain independent549 within unchanged tolerance')
    own=pd.read_csv(OUT/'COEF.csv').sort_values(['cut','h','ticker'])
    keys=['cut','h','ticker']
    for _,g in own.groupby(keys):
        for c in g.columns.difference(keys):
            np.testing.assert_allclose(g[c],g[c].iloc[0],rtol=1e-12,atol=1e-14,equal_nan=True)
    own=own.drop_duplicates(keys).set_index(keys).sort_index()
    primary=pd.read_csv(ROOT/'early_552/COEF.csv').set_index(keys).sort_index()
    pd.testing.assert_index_equal(own.index,primary.index)
    np.testing.assert_array_equal(own[['n_a','n_s']],primary[['n_a','n_s']])
    fit=pd.read_csv(OUT/'FIT_AUDIT.csv')
    print('PASS frozen coefficient keys/counts',len(own),'own pg',fit.pg.max(),'primary certified pg',fit.stored_pg_independent.max(),'beta distance',fit.max_beta_difference.max())
    assert fit.pg.max()<=1e-9 and fit.stored_pg_independent.max()<=1e-9
    print('PASS early552:162validation306diagnostics30decomposition162unbounded6ray663coefficient keys')
