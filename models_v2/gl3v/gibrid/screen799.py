"""K802. Measurement, no use of future labels."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue798 as old,queue799 as r

DIR=ROOT/'early_799'


def branch(tag,yr,out):
    base=ROOT/'early_798/blocks.csv'
    assert sha256(base.read_bytes()).hexdigest()=='cc7681433dd865ae67c067f20faa67bee00f29e06f371e2a666e13149746abf4'
    ref=pd.read_csv(base,dtype={'block':str}).set_index(['branch','block'])
    panel,inputs=read(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    s=dates[dates>=np.datetime64('2015-01-01')]
    assert len(names)==17
    own=np.zeros((len(s),17,13),dtype='<i8')
    last=np.empty((len(s),17),dtype='datetime64[D]')
    f=np.empty((len(s),17,44),dtype='<i8')
    data={}
    for j,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        bars=inputs[name]
        endpoints=old.endpoints(bars,d)
        data[name]=d,endpoints
        own[:,j],last[:,j]=old.query(d,endpoints,s)
        f[:,j]=r.query(d,r.measure(bars,d),s)
        for b in blocks(yr):
            start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
            ix=np.flatnonzero((s>=start)&(s<=end))
            for pos in ix[[0,-1]]:
                day=s[pos]
                before=d[d<day]
                x=bars[bars.timestamp<pd.Timestamp(day)]
                a=r.query(before,r.measure(x,before),s[[pos]])
                np.testing.assert_array_equal(a[0],f[pos,j])
    v=old.total(own,last)
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        ix=np.flatnonzero((s>=start)&(s<=end))
        assert sha(v[ix])==ref.loc[(tag,str(b)),'sha256']
        spans[str(b)]=ix
    totals=[]
    for b,ix in spans.items():
        key=dict(branch=tag,block=b)
        z=f[ix]
        total=np.zeros((3,3),int)
        for j,name in enumerate(names):
            desc,values,count=r.summarize(z[:,j],v[ix,j],*data[name],s[ix])
            out['detail'].append(dict(**key,ticker=name,**desc))
            out['moments'].extend(dict(**key,ticker=name,**a) for a in values)
            total+=count
        for h,row in zip(r.H,total):
            out['blocks'].append(dict(**key,h=h,days=len(z),sha256=sha(z),**dict(zip('NWU',row))))
        totals.append(total)
    for h,tab in zip(r.H,np.array(totals).transpose(1,2,0)):
        for k,column in zip('NWU',tab):
            wins=(column[:-1]==17).sum()
            o=int(column[-1]==17)
            out['gate'].append(dict(branch=tag,h=h,channel=k,wins=wins,outer=o,
                passed=int(wins*4>=3*(len(column)-1) and o)))
    return f[s<np.datetime64('2016-01-01')]


def run(check):
    guard(798,check,799)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue798.py','tests/gl3v_gibrid/test_queue799.py'],check=True)
    out=dict(detail=[],moments=[],blocks=[],gate=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','moments','blocks']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    assert [len(x) for x in tables.values()]==[306,918,54,18]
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
