"""K585 §23. All archived comparisons to the diagnostic calendar."""
import sys
import pandas as pd
import numpy as np
from .g005_outputs import ROOT,DATA
from .compact519 import read
from .round_report import save


def differences():
    result = []
    for period in ('full','T2019','extended'):
        for h in (1,5,22):
            for k in (5,22,63):
                def get(n):
                    rule = f'H{n}_P{k}'
                    df = read(DATA/f'krug_{n}'/f'{rule}_{period}_h{h}.parquet')
                    if not np.isfinite(df[rule]).all() or not df[rule].gt(0).all():
                        raise ValueError('bad forecast')
                    return df.set_index(['ticker','date','tp'])[rule]
                old,new = get(580),get(582)
                pd.testing.assert_index_equal(old.index,new.index,exact=True)
                for t,g in abs(old-new).groupby(level='ticker'):
                    result.append(dict(period=period,h=h,k=k,ticker=t,n=len(g),
                                       changed=int(g.ne(0).sum()),max_abs=g.max()))
    if len(result)!=27*17:
        raise ValueError('coverage')
    return pd.DataFrame(result)


if __name__=='__main__':
    save(ROOT/'deep_582/DIFF580.csv',differences().to_csv(index=False),'--check' in sys.argv)
