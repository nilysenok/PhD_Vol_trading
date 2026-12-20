"""Eight common sign assignments, each admitting independent name-specific magnitudes."""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import sys,os
import numpy as np
import pandas as pd
from . import screen
from .bank import HERE,ref


def one(key,job):
    row=screen.one(key,job)
    x=screen.DATA[0][key]
    if row['block']=='2015Q1':
        return row
    i,j,f=job
    base,z,s=screen.DATA[2].design(x,row['h'],j,f)
    wmin,name,bench,valid,_=screen.reference(x)
    w=wmin[valid]
    r=x['y'][valid]/base[valid]
    idx=(17*s+np.arange(17))[valid]
    options=[]
    for sign in (-1.,1.):
        half=sign*z[valid]*.5
        lo,hi,error=screen.verify(idx,r*np.exp(-half),half,w,51,1.)
        options.append((lo.reshape(3,17),hi.reshape(3,17)))
        row['error']=max(row['error'],error)
    # Each state can choose a sign, while the magnitude in that state is unrestricted.
    outcomes=np.stack([[sum(options[b][k][i] for i,b in enumerate(bits)) for k in (0,1)]
                       for bits in product(range(2),repeat=3)])
    low,high=outcomes.sum(2).min(0)-bench
    width=int((outcomes[:,0]<=name+1e-10/17).sum(1).max())
    assert low>=row['bound']-1e-10 and width<=row['breadth'] and high>=low-1e-11
    row.update(bound=low,upper=high,breadth=width,possible=int(row['possible'] and low<=1e-10))
    return row


def work(job):
    return [one(key,job) for key in screen.DATA[0]]


def run(n,write):
    for name in ['coherent.py','screen.py','bank.py','mathq.py','independent.py','settlement.py','verify_settle.py',
                 'SEAL.json','DUE.json','GATES.md',f'BOUND{n}.md',f'wave{n}.py',f'verify{n}.py']:
        ref.frozen(HERE/name)
    jobs=[(25*f+j,j,f) for f in range(5) for j in range(25)]
    with ProcessPoolExecutor(5,initializer=screen.init,initargs=(os.environ['GIBRID_CACHE'],n)) as pool:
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
    run(int(sys.argv[1]),bool(sys.argv[2:]))
