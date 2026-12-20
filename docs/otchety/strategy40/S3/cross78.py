import sys
import numpy as np
from unittest.mock import patch
import extra
import rules78
import peer78
from panel70 import demand
from states import expand
import series

counts = {}


def signals(g,n):
    demand(n==78,'round')
    out = {'K0':g['k'],'K1':g['k']}
    for j in range(17):
        args = g['c'],j,g['lag_index'],g['aligned']
        a,b = rules78.signals(*args),peer78.signals(*args)
        for key in a:
            for x,y in zip(a[key],b[key]):
                np.testing.assert_array_equal(x,y,err_msg=f'{key}/{j}')
            counts.setdefault(key,np.zeros((len(g['end'])//9,17),bool))[a[key][0]//9,j] = True
        x,y = (expand(g['o'][:,j],g['c'][:,j],g['k'][:,j],g['end'],z,peer)
               for z,peer in ((a,False),(b,True)))
        for key in x:
            np.testing.assert_array_equal(x[key],y[key])
            out.setdefault(key,np.zeros_like(g['k']))[:,j] = x[key]
    return out


def decompose(f,g,x,w):
    ans = extra.decompose(f,g,x,w)
    ans.update({'eligible_'+key:counts[key][f.row] for key in 'ABC'})
    return ans


if __name__=='__main__':
    with patch.object(series.r,'grid',extra.grid),patch.object(series,'signals',signals), \
         patch.object(series,'decompose',decompose):
        series.main(78,sys.argv[1])
