"""Supply historical session dates to the fixed, lagged feature builder."""
from unittest.mock import patch
import detail3
import sys
import numpy as np


def setup(stack):
    detail3.setup(stack)
    old = detail3.dated148.r.rank
    base = detail3.twice
    def rank(n,f,g):
        assert n==172
        day = f.ds.to_numpy(dtype='datetime64[D]').astype(int)
        assert np.all(np.diff(day)>0)
        def both(number,d):
            return base(number,dict(d,ordinal=day))
        with patch.object(detail3,'twice',both):
            return old(n,f,g)
    stack.enter_context(patch.object(detail3.dated148.r,'rank',rank))


if __name__=='__main__':
    detail3.s.main(int(sys.argv[1]),sys.argv[2],setup)
