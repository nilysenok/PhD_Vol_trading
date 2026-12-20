"""Exact box relaxation conditional on prior directional agreement. No fitted weights."""
import os,sys,importlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from .bank import HERE,N,restore,source,score,ref
from . import issue,screen


class Conditional:
    def __init__(self,module):
        self.module=module

    def design(self,x,h,j,f):
        a,z,s=self.module.design(x,h,j,f)
        move=self.direction[s*17+np.arange(17)]*z*.5
        return a*np.exp(move),move,s

    @staticmethod
    def shared(h,f):
        return False


def init(cache,g):
    issue.init(cache)
    main,other=issue.get_modules(g)
    screen.DATA=issue.DB,score.controls(source.OLD)[0],Conditional(main),Conditional(other)


def work(job):
    _,j,f=job
    data,_,main,other=screen.DATA
    rows=[]
    history={}
    for key,meta in issue.schedule().items():
        h=meta['h']
        hist=history.setdefault((meta['tag'],h),[])
        for side in [main,other]:
            side.direction=side.module.signs(hist,h,j,f)
        np.testing.assert_array_equal(main.direction,other.direction)
        assert np.isin(main.direction,[-1,0,1]).all()
        row=screen.one(key,job)
        row['open_states']=np.count_nonzero(main.direction)
        rows.append(row)
        if 'Q' in key:
            hist.append((issue.DATA[key],data[key]['y']))
    return rows


def run(n,write):
    for name in ['signed.py','screen.py','bank.py','mathq.py','independent.py','settlement.py','verify_settle.py',
                 'SEAL.json','DUE.json','GATES.md',f'BOUND{n}.md',f'wave{n}.py',f'verify{n}.py']:
        ref.frozen(HERE/name)
    jobs=[(25*f+j,j,f) for f in range(5) for j in range(25)]
    with ProcessPoolExecutor(5,initializer=init,initargs=(os.environ['GIBRID_CACHE'],n)) as pool:
        out=[r for part in pool.map(work,jobs) for r in part]
    df=pd.DataFrame(out)
    assert len(df)==6750 and df.error.max()<1e-11
    tab=screen.aggregate(df)
    screen.save(HERE/f'bounds{n}.csv',df,write)
    screen.save(HERE/f'ceiling{n}.csv',tab,write)
    by=tab.groupby(['family','id','h']).can.min().unstack()
    print('MAX ERROR',df.error.max(),(df.upper-df.bound).max())
    print(by.assign(all_h=by.min(axis=1)).groupby(level=0).sum())
    print('both branches and all h',int(by.min(axis=1).sum()))


if __name__=='__main__':
    assert __debug__ and sys.argv[2:] in ([],['--write'])
    run(int(sys.argv[1]),sys.argv[2:]==['--write'])
