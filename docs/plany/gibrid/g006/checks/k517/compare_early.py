"""Полная сверка ранних панелей и статистик К520."""
from registered import DOC,HERE
import pandas as pd
import numpy as np


def audit(name,keys):
    file=name+'.csv'
    a,b=[pd.read_csv(d/file).set_index(keys).sort_index() for d in (HERE,DOC/'early_517')]
    assert a.index.is_unique and b.index.is_unique
    pd.testing.assert_index_equal(a.index,b.index)
    assert set(a)==set(b)
    peak=0.
    for c in a:
        if c in ['n','names','J','zeros']:
            np.testing.assert_array_equal(a[c],b[c])
        else:
            np.testing.assert_allclose(a[c],b[c],rtol=1e-12,atol=1e-14,err_msg=c)
            peak=max(peak,(a[c]-b[c]).abs().max())
    print('PASS',len(a),name,'peak',peak,flush=True)
    return a.reset_index()


if __name__=='__main__':
    d=audit('validation',['branch','block','h','k'])
    z=audit('diagnostics',['branch','h','ticker'])
    assert len(d)==162 and len(z)==102
    for (branch,h,k),group in d.groupby(['branch','h','k']):
        outer=group.block.isin(['2016','2018'])
        internal=group[~outer]
        margin=group.model-group.control
        good=int((internal.model<internal.control).sum())
        assert len(internal)==(4 if branch=='full' else 12)
        print(branch,h,k,float(margin[outer].item()),good,len(internal),flush=True)
