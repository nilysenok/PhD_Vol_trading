"""K546A. Track the exact arguments of all historical root evaluations."""
from unittest.mock import patch
import sys
import numpy as np
import pandas as pd
from . import krug543_545 as m
from .round_batch import guard

if __name__=='__main__':
    guard(543,True,543)
    original = m.root
    counts = dict(calls=0,extra_branch=0,different=0)
    def checked(v,r,w,n):
        new = original(v,r,w,n)
        counts['calls'] += 1
        if n>=22 and np.any(v) and not np.any(w*r):
            counts['extra_branch'] += 1
            if new!=0.:
                counts['different'] += 1
                raise ValueError('Historical correction requires separate registration')
        return new
    with patch.object(m,'root',checked):
        m.day.early(543,m,True)
        print('early',counts,flush=True)
        m.warmup()
        m.execute(543,True)
        print('both',counts,flush=True)
    assert counts['calls']>0
    out = m.ROOT/'precision_543'
    out.mkdir(exist_ok=True)
    m.day.save(out/'calls.csv',pd.DataFrame([counts]).to_csv(index=False),'--check' in sys.argv)
