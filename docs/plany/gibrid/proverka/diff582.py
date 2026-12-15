"""K585 §23 direct comparison of forecasts, without recomputing losses."""
from krug582 import ROOT,DATA,TICKERS,K,H,clock
import numpy as np
import pandas as pd
def compare():
    assert (ROOT/'proverka/VERDIKT_EARLY_582.md').is_file()
    assert (ROOT/'early_582/DECISION.md').is_file()
    assert (ROOT/'deep_582/COEF.csv').read_bytes()==(ROOT/'deep_580/COEF.csv').read_bytes()
    keys=['date','tp','ticker']
    def fetch(n):
        rule=f'H{n}_P{k}'
        a=clock.old.compact519.read(DATA/f'krug_{n}/{rule}_{period}_h{h}.parquet')
        assert not a.duplicated(keys).any() and a.ticker.nunique()==17
        return a.set_index(keys)[rule].sort_index()
    results=[]
    for period in ('full','T2019','extended'):
        for h in H:
            for k in K:
                u,v=fetch(580),fetch(582)
                pd.testing.assert_index_equal(u.index,v.index)
                delta=abs(v-u)
                assert np.isfinite(delta).all()
                for name,row in delta.groupby(level='ticker'):
                    results.append(dict(period=period,h=h,k=k,ticker=name,n=len(row),changed=row.ne(0).sum(),max_abs=row.max()))
    own=pd.DataFrame(results)
    assert len(own)==459 and own.n.sum()==752043
    own.to_csv(ROOT/'proverka/DIFF580_582.csv',mode='x',index=False)
    print('K585 paired',len(own),own.n.sum(),'different',own.changed.sum(),'max_abs',own.max_abs.max(),flush=True)
    ref=pd.read_csv(ROOT/'deep_582/DIFF580.csv',float_precision='round_trip')
    order=['period','h','k','ticker']
    pd.testing.assert_frame_equal(own.set_index(order).sort_index(),ref.set_index(order).sort_index()[['n','changed','max_abs']],check_exact=True)
    print('PASS independent DIFF580')
if __name__=='__main__':compare()
