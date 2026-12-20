"""Empty-spell attribution using the two signed archives after execution."""
import numpy as np
from read3 import load,flow3,a


def episodes():
    fields = ['rights','ranking','main_orders','main_fills','main_held','main_P','main_C','main_G']
    old = load(148,flow3.S2,fields)['B']
    x = load(157,fields=fields)
    for k,v in old.items():
        np.testing.assert_array_equal(x['D'][k],v)
    days = a.read_dates().astype('datetime64[D]')
    for key in 'ABCDEF':
        vacant = ~x[key]['rights'][::9][-len(days):].any(1)
        enters = np.flatnonzero(vacant&~np.r_[False,vacant[:-1]])
        leaves = np.flatnonzero(~vacant&np.r_[False,vacant[:-1]])
        ends = list(leaves)+[len(days)]
        print(key, int(vacant.sum()),'  '.join(
            f"{days[i]}…{days[ends[j]-1]}" for j,i in enumerate(enters)))


if __name__=='__main__':
    episodes()
