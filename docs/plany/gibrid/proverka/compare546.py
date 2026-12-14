from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_546'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_546')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if name=='diagnostics' and col=='pg':
            mask=a.index.get_level_values('k')==5
            np.testing.assert_allclose(a.loc[mask,col],b.loc[mask,col],rtol=1e-12,atol=1e-14)
            assert (a.loc[~mask,col]<=1e-9).all() and (b.loc[~mask,col]<=1e-9).all()
            print('pgjoint max own/author',a.loc[~mask,col].max(),b.loc[~mask,col].max())
            continue
        if col in ('n','names','zeros','available','changed','up','down','high','rows','p5','p22','p63','active'):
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

    current=d.set_index(['branch','block','h','k']).sort_index()
    previous=pd.read_csv(ROOT/'proverka/early_545/validation.csv').set_index(['branch','block','h','k']).reindex(current.index)
    np.testing.assert_array_equal(current[['control','v0','diagonal']],previous[['control','v0','diagonal']])
    print('PASS162C/D/U controls precisely retained from545')
