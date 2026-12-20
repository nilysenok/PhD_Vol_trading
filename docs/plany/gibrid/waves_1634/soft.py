"""Conditional radius in each state. Inherit all registered block checks from signed."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import os,sys
from .bank import HERE,score,source,ref
from . import issue,screen


class Radius:
    def __init__(self,module):
        self.module=module

    def design(self,x,h,j,f):
        a,z,s=self.module.design(x,h,j,f)
        return a,self.direction[s*17+np.arange(17)]*z,s

    @staticmethod
    def shared(h,f):
        return False


def work(job):
    _,j,f=job
    data,_,main,other=screen.DATA
    rows=[]
    history={}
    for key,meta in issue.schedule().items():
        h=meta['h']
        hist=history.setdefault((meta['tag'],h),[])
        for side in [main,other]:
            side.direction=side.module.attenuation(hist,h,j,f)
            assert side.direction.shape==(51,) and side.direction.min()>=0 and side.direction.max()<=1.+1e-12
        np.testing.assert_allclose(main.direction,other.direction,atol=1e-11,rtol=0.)
        x=screen.one(key,job)
        x['attenuation']=main.direction.mean()
        rows.append(x)
        if 'Q' in key:
            hist.append((issue.DATA[key],data[key]['y']))
    return rows


def init(cache,g):
    issue.init(cache)
    main,other=issue.get_modules(g)
    screen.DATA=issue.DB,score.controls(source.OLD)[0],Radius(main),Radius(other)


def run(write):
    for name in ('soft.py','signed.py','wave10.py','verify10.py','verify9.py','BOUND11.md',
                 'wave11.py','verify11.py','DUE.json','settlement.py','verify_settle.py','screen.py'):
        ref.frozen(HERE/name)
    jobs=[(25*f+j,j,f) for f in range(5) for j in range(25)]
    with ProcessPoolExecutor(5,initializer=init,initargs=(os.environ['GIBRID_CACHE'],11)) as pool:
        out=[r for part in pool.map(work,jobs) for r in part]
    df=pd.DataFrame(out)
    assert len(df)==6750 and df.error.max()<1e-11
    tab=screen.aggregate(df)
    screen.save(HERE/'bounds11.csv',df,write)
    screen.save(HERE/'ceiling11.csv',tab,write)
    by=tab.groupby(['family','id','h']).can.min().unstack()
    print('MAX ERROR',df.error.max(),(df.upper-df.bound).max())
    print(by.assign(all_h=by.min(axis=1)).groupby(level=0).sum())
    print('both branches and all h',int(by.min(axis=1).sum()))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
