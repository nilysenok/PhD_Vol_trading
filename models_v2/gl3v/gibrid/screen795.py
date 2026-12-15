"""K798. Preflight without anchors, outcomes or losses."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue795 as r

DIR=ROOT/'early_795'


def branch(tag,yr,out):
    names,dates,rv=r.prepare(source(f'{yr}-12-31'))
    assert len(names)==17
    s=dates[dates>=np.datetime64('2015-01-01')]
    f,used=r.query(dates,rv,s)
    single=(np.isfinite(rv[used]).sum(1)==1).sum()
    out['dates'].append(dict(branch=tag,days=len(used),single=single))
    for j in range(len(names)):
        masked=rv.copy()
        masked[:,j]=np.nan
        other,_=r.query(dates,masked,s)
        np.testing.assert_array_equal(other[:,j,3:],f[:,j,3:])
    totals=[]
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        key=dict(branch=tag,block=str(b))
        ix=np.flatnonzero((s>=start)&(s<=end))
        z=f[ix]
        for pos in ix[[0,-1]]:
            before=dates<s[pos]
            a,_=r.query(dates[before],rv[before],s[[pos]])
            np.testing.assert_array_equal(a[0],f[pos])
        total=np.zeros(3,int)
        for j,name in enumerate(names):
            d=r.describe(z[:,j])
            out['detail'].append(dict(**key,ticker=name,**d))
            total+=r.support(d)
        out['blocks'].append(dict(**key,days=len(z),sha256=sha(z),**dict(zip('ACT',total))))
        totals.append(total)
    for k,column in zip('ACT',np.array(totals).T):
        wins=(column[:-1]==17).sum()
        o=int(column[-1]==17)
        out['gate'].append(dict(branch=tag,channel=k,wins=wins,outer=o,
            passed=int(wins*4>=3*(len(column)-1) and o and single==0)))
    return f[s<np.datetime64('2016-01-01')]


def run(check):
    guard(795,check,795)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue795.py'],check=True)
    out=dict(detail=[],blocks=[],dates=[],gate=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','blocks']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    assert [len(x) for x in tables.values()]==[306,18,2,6]
    DIR.mkdir(exist_ok=True)
    for key,t in tables.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(t),sha256(data).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
