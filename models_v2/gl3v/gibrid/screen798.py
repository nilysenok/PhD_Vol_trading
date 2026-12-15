"""K801. Coverage and stability of signed suffix records."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue798 as r

DIR=ROOT/'early_798'


def branch(tag,yr,out):
    panel,inputs=read(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    s=dates[dates>=np.datetime64('2015-01-01')]
    assert len(names)==17
    own=np.zeros((len(s),17,13),dtype='<i8')
    last=np.empty((len(s),17),dtype='datetime64[D]')
    for j,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        bars=inputs[name]
        own[:,j],last[:,j]=r.query(d,r.endpoints(bars,d),s)
        for b in blocks(yr):
            start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
            ix=np.flatnonzero((s>=start)&(s<=end))
            for pos in ix[[0,-1]]:
                day=s[pos]
                before=d[d<day]
                x=bars[bars.timestamp<pd.Timestamp(day)]
                a,v=r.query(before,r.endpoints(x,before),s[[pos]])
                np.testing.assert_array_equal(a[0],own[pos,j])
                np.testing.assert_array_equal(v[0],last[pos,j])
    other=r.foreign(own,last)
    for j in range(17):
        omit=own.copy()
        omit[:,j]=0
        np.testing.assert_array_equal(r.foreign(omit,last)[:,j],other[:,j])
    f=r.total(own,last)
    totals=[]
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        key=dict(branch=tag,block=str(b))
        ix=np.flatnonzero((s>=start)&(s<=end))
        z=f[ix]
        total=np.zeros(3,int)
        for j,name in enumerate(names):
            d=r.describe(z[:,j])
            out['detail'].append(dict(**key,ticker=name,**d))
            total+=r.support(d)
        out['blocks'].append(dict(**key,days=len(z),sha256=sha(z),**dict(zip('FAS',total))))
        totals.append(total)
    for k,column in zip('FAS',np.array(totals).T):
        wins=(column[:-1]==17).sum()
        o=int(column[-1]==17)
        out['gate'].append(dict(branch=tag,channel=k,wins=wins,outer=o,
            passed=int(wins*4>=3*(len(column)-1) and o)))
    return f[s<np.datetime64('2016-01-01')]


def run(check):
    guard(798,check,798)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue798.py'],check=True)
    out=dict(detail=[],blocks=[],gate=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','blocks']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    assert [len(x) for x in tables.values()]==[306,18,6]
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
