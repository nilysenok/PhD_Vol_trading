"""K817. Only dated measurements, no future labels."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen811 import read, blocks, cache621
from . import queue814 as r

DIR=ROOT/'early_814'


def branch(tag,yr,out):
    r.prev.geometry.cache_clear()
    path=ROOT/'early_813/blocks.csv'
    assert sha256(path.read_bytes()).hexdigest()=='f9820e8a0dc1b4ff7cfb444685b9dd11b1d90abfad9a9ef4aeecd033473da9b2'
    ref=pd.read_csv(path,dtype={'block':str}).set_index(['branch','block'],verify_integrity=True)
    panel,inputs=read(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    s=dates[dates>=np.datetime64('2015-01-01')]
    assert len(names)==17
    old=np.empty((len(s),17,24),dtype='<i8')
    f=np.empty((len(s),17,36),dtype='<i8')
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        spans[str(b)]=np.flatnonzero((s>=start)&(s<=end))
    for j,name in enumerate(names):
        axis=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        old[:,j]=r.prev.personal(axis,inputs[name],s)
    for b,ix in spans.items():
        assert sha256(old[ix].tobytes()).hexdigest()==ref.loc[(tag,b),'sha256']
    for j,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        bars=inputs[name]
        f[:,j]=r.personal(d,bars,s)
        for ix in spans.values():
            for pos in ix[[0,-1]]:
                day=s[pos]
                before=d[d<day]
                x=bars[bars.timestamp<pd.Timestamp(day)]
                a=r.personal(before,x,s[[pos]])
                np.testing.assert_array_equal(a[0],f[pos,j])
    totals=[]
    for b,ix in spans.items():
        key=dict(branch=tag,block=b)
        z=f[ix]
        total=np.zeros(3,int)
        for j,name in enumerate(names):
            desc,values=r.summarize(z[:,j],old[ix,j])
            out['detail'].append(dict(**key,ticker=name,**desc))
            total+=values
        out['blocks'].append(dict(**key,days=len(z),sha256=sha256(z.tobytes()).hexdigest(),
                                  **dict(zip('XRT',total))))
        totals.append(total)
    for k,column in zip('XRT',np.array(totals).T):
        wins=(column[:-1]==17).sum()
        o=int(column[-1]==17)
        out['gate'].append(dict(branch=tag,channel=k,wins=wins,outer=o,
            passed=int(wins*4>=3*(len(column)-1) and o)))
    return f[s<np.datetime64('2016-01-01')]


def run(check):
    guard(813,check,814)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue811.py',
                    'tests/gl3v_gibrid/test_queue813.py','tests/gl3v_gibrid/test_queue814.py'],check=True)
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
