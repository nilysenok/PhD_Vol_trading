"""Count actual turnover, before-cost cash and lagged control pauses."""
import numpy as np
from read3 import load,table,a


def describe():
    x = load(186,fields=['main_reasons','ranking','main_fills','fee','gross'])
    ds = a.read_dates()
    c,f = (x[k]['main_reasons'][-len(ds):] for k in 'CF')
    idx = np.flatnonzero(x['H']['ranking'])
    assert not c[~x['H']['ranking']].any() and not f[~x['H']['ranking']].any()
    np.testing.assert_array_equal((c[idx[:-1]]==3).any(1),(f[idx[1:]]==4).any(1))
    rows = []
    for k in 'ABCDEFH':
        b = x[k]
        for half in ('h1','h2'):
            m = a.rubrics(ds)[half]
            count = np.count_nonzero(b['main_fills'][-9*len(m):][m.repeat(9)])
            amount = 100*b['gross'][m].sum()
            charges = 100*b['fee'][m].sum()
            assert abs(charges-count*.05/3)<1e-10
            rows.append([k,half,count,round(amount,3),round(charges,3),round(amount-charges,3)])
    print(table(['Книга','Часть','Исполнений','До платы','Расходы','Чистая'],rows))


if __name__=='__main__':
    describe()
