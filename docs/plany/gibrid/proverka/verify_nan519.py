"""Only registered origin keys. Compare masked logcosh to its original elementwise form."""
from pathlib import Path
import numpy as np
import pandas as pd
import krug519 as a
import compact519

if __name__=='__main__':
    assert (a.ROOT/'krug_519/REZ.csv').is_file()
    a.FINAL_APPROVED=True
    for period,end in [('T2019','2019-12-31'),('full','2025-12-31'),('extended','2026-02-03')]:
        raw=a.read_raw(end)
        for h in a.H:
            path=a.DATA/f'krug_519/H519_P5_{period}_h{h}.parquet'
            p=compact519.read(path)
            q=a.control.features(raw,p[['ticker','date']])
            assert np.array_equal(q.B.isna(),q.x.isna()) and not np.isinf(q.x).any()
            x=q.x.to_numpy()
            with np.errstate(invalid='ignore'):
                old=np.logaddexp(x,-x)-np.log(2.)
            with np.errstate(invalid='raise'):
                np.testing.assert_array_equal(a.logcosh(x),old)
            for k in a.K:
                name=f'H519_P{k}'
                saved=compact519.read(a.DATA/f'krug_519/{name}_{period}_h{h}.parquet')
                pd.testing.assert_frame_equal(saved[['ticker','date']],p[['ticker','date']],check_exact=True)
                bad=q.B.isna()
                np.testing.assert_array_equal(saved.loc[bad,name],saved.loc[bad,'H152_P22'])
                np.testing.assert_array_equal(saved.loc[bad,['b1','b2','b3']],0.)
            print('PASS missing B / x, unchanged control and zero b',period,h,int(q.B.isna().sum()))
