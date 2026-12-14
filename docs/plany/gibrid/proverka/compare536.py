from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_536'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_536')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','up','down','high','known','events','sync','alerts','false'):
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
    assert len(audit('events',['branch','h','k']))==18
    for (branch,h,k),group in d.groupby(['branch','h','k']):
        outer=group.block.isin(['2016','2018'])
        internal=group[~outer]
        good=int((internal.model<internal[['control','diagonal']].min(axis=1)).sum())
        assert len(internal)==(4 if branch=='full' else 12)
        print(branch,h,k,'external',bool((group.model<group[['control','diagonal']].min(axis=1))[outer].item()),'quarters',good,len(internal))
