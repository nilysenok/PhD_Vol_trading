"""K814. Only dated measurements, no future labels."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read as old_read
from . import flow530,parts522
from .screen686 import blocks
from . import cache621,queue811 as r

DIR=ROOT/'early_811'


def read(end):
    panel,old=old_read(end)
    ref=pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref=ref[ref.source_id.eq('S02')].set_index(['block','ticker'],verify_integrity=True)
    table=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'],verify_integrity=True)
    bars={}
    for name in sorted(old):
        a=flow530.read(name,end,ref)
        row=table.loc[end,name]
        if len(a)!=row.rows or parts522.digest(a)!=row.sha256:
            raise ValueError('OHLCV')
        for field in ('timestamp','open','close'):
            np.testing.assert_array_equal(a[field].to_numpy(),old[name][field].to_numpy())
        bars[name]=a
    return panel,bars


def branch(tag,yr,out):
    panel,inputs=read(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    s=dates[dates>=np.datetime64('2015-01-01')]
    assert len(names)==17
    f=np.empty((len(s),17,49,4),dtype='<i8')
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        spans[str(b)]=np.flatnonzero((s>=start)&(s<=end))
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
    sync=[r.coincident(f[:,:,k::3]) for k in range(3)]
    totals=[]
    for b,ix in spans.items():
        key=dict(branch=tag,block=b)
        z=f[ix]
        total=np.zeros(3,int)
        for j,name in enumerate(names):
            passed=[]
            for phase in range(3):
                desc,values=r.summarize(z[:,j,phase::3],sync[phase][ix,j])
                out['detail'].append(dict(**key,ticker=name,phase=phase,**desc))
                passed.append(values)
            total+=np.all(passed,axis=0)
        out['blocks'].append(dict(**key,days=len(z),sha256=sha256(z.tobytes()).hexdigest(),
                                  **dict(zip('OST',total))))
        totals.append(total)
    for k,column in zip('OST',np.array(totals).T):
        wins=(column[:-1]==17).sum()
        o=int(column[-1]==17)
        out['gate'].append(dict(branch=tag,channel=k,wins=wins,outer=o,
            passed=int(wins*4>=3*(len(column)-1) and o)))
    return f[s<np.datetime64('2016-01-01')]


def run(check):
    guard(810,check,811)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue811.py'],check=True)
    out=dict(detail=[],blocks=[],gate=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','blocks']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    assert [len(x) for x in tables.values()]==[918,18,6]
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
