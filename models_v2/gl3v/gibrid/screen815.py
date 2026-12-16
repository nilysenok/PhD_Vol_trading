"""K818. Only dated measurements, no future labels."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen777 import inputs, blocks, cache621
from . import queue815 as r

DIR=ROOT/'early_815'


def branch(tag,yr,out):
    panel,names,s,_,issue=inputs(tag,yr)
    assert len(names)==17
    hist=r.history(panel,names,s)
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        spans[str(b)]=np.flatnonzero((s>=start)&(s<=end))
    for ix in spans.values():
        for pos in ix[[0,-1]]:
            short=r.history(panel[panel.date<pd.Timestamp(s[pos])],names,s[[pos]])
            for full,prefix in zip(hist,short):
                np.testing.assert_array_equal(full[[pos]],prefix)
    stamps=[]
    for q,h in enumerate((1,5,22),1):
        f=r.measure(hist,issue[:,:,0],issue[:,:,q])
        stamps.append(f)
        totals=[]
        for b,ix in spans.items():
            key=dict(branch=tag,block=b,h=h)
            z=f[ix]
            total=np.zeros(3,int)
            for j,name in enumerate(names):
                desc,values=r.summarize(z[:,j])
                out['detail'].append(dict(**key,ticker=name,**desc))
                total+=values
            out['blocks'].append(dict(**key,days=len(z),sha256=sha256(z.tobytes()).hexdigest(),
                                      **dict(zip('UPM',total))))
            totals.append(total)
        for k,column in zip('UPM',np.array(totals).T):
            wins=(column[:-1]==17).sum()
            o=int(column[-1]==17)
            out['gate'].append(dict(branch=tag,h=h,channel=k,wins=wins,outer=o,
                passed=int(wins*4>=3*(len(column)-1) and o)))
    return np.stack(stamps,axis=1)[s<np.datetime64('2016-01-01')]


def run(check):
    guard(813,check,815)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue814.py',
                    'tests/gl3v_gibrid/test_queue815.py'],check=True)
    out=dict(detail=[],blocks=[],gate=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','blocks']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    assert [len(x) for x in tables.values()]==[918,54,18]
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
