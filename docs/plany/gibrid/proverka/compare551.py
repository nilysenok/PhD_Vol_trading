from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'proverka/early_551'


def audit(name,keys):
    a,b=[pd.read_csv(d/f'{name}.csv').set_index(keys).sort_index() for d in (OUT,ROOT/'early_551')]
    assert a.index.is_unique and b.index.is_unique and set(a.columns)==set(b.columns)
    pd.testing.assert_index_equal(a.index,b.index)
    for col in a.columns:
        if col in ('n','names','zeros','available','changed','n_a','n_s','eligible','raised','lowered','veto','mixed','short','day','up','down','high','rows','p5','p22','p63'):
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

    assert len(audit('timing',['branch','h','k']))==18
    current=d.set_index(['branch','block','h','k']).sort_index()
    previous=pd.read_csv(ROOT/'proverka/early_549/validation.csv').set_index(['branch','block','h','k']).reindex(current.index)
    np.testing.assert_allclose(current.control,previous.control,rtol=1e-12,atol=1e-14)
    print('PASS162D controls retain independent549D within unchanged numerical tolerance')
