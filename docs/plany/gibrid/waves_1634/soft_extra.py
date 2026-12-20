"""Run another registered class with the same conditional-radius certificate."""
import os,sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from . import soft,screen
from .bank import HERE,ref


def run(n,write):
    for name in ('soft.py','soft_extra.py','wave10.py','verify10.py','verify9.py','BOUND11.md',
                 'wave11.py','verify11.py','DUE.json','settlement.py','verify_settle.py','screen.py',
                 f'wave{n}.py',f'verify{n}.py',f'BOUND{n}.md'):
        ref.frozen(HERE/name)
    jobs=[(25*f+j,j,f) for f in range(5) for j in range(25)]
    with ProcessPoolExecutor(5,initializer=soft.init,initargs=(os.environ['GIBRID_CACHE'],n)) as pool:
        out=[r for part in pool.map(soft.work,jobs) for r in part]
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
