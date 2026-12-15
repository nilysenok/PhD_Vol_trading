"""K792. Measurement stability only, with no forward targets."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue789 as r

DIR=ROOT/'early_789'


def branch(tag,yr,out):
    frame,inputs=read(f'{yr}-12-31')
    z=r.records(frame,inputs)
    out['files'].append(dict(branch=tag,rows=len(z),sha256=sha(z)))
    for (name,year),g in frame.groupby(['ticker',frame.date.dt.year]):
        x=z[g.index]
        live=x[:,0]>0
        a,m,R,C=x.T.tolist()
        out['annual'].append(dict(branch=tag,ticker=name,year=year,days=len(g),ready=sum(a),m=sum(m),
            full=m.count(49),empty=int(((x[:,1]==0)&live).sum()),negative=int((x[:,3]<0).sum()),R=sum(R),C=sum(C)))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        key=dict(branch=tag,block=str(b))
        totals={pair:[] for pair in r.MATCH}
        ready=0
        for name,g in frame.groupby('ticker',sort=True):
            d=g.date.to_numpy('datetime64[D]')
            x=z[g.index]
            train,test=r.split(x,d,start,end)
            prefix=d<start
            cut=x.copy()
            cut[~prefix]=0
            assert train==r.split(x[prefix],d[prefix],start,end)[0]==r.split(cut,d,start,end)[0]
            weights,info,ok=r.fit(train)
            u=r.stats(train)
            v=r.stats(test)
            ok=int(ok and len(test)>=22 and r.moments(v)[2]>0)
            ready+=ok
            last=d[prefix&(x[:,0]>0)]
            detail=dict(**key,ticker=name,n=len(train),test=len(test),last=str(last[-1]) if len(last) else '',
                        groups=len(set(t[0] for t in train)),nextgroups=len(set(t[0] for t in test)),active=ok,**info)
            now={k:r.variance(v,t) for k,t in weights.items()}
            for rule,w in weights.items():
                out['detail'].append(dict(**detail,rule=rule,weight=float(w),trainvar=float(r.variance(u,w)),
                    testvar=float(now[rule]),gain=float(now['Z']-now[rule])))
            for rule,ref in r.MATCH:
                totals[rule,ref].append(now[ref]-now[rule])
        for (rule,ref),gain in totals.items():
            assert len(gain)==17
            names=sum(x>0 for x in gain)
            win=int(ready==17 and names>=9 and sum(gain)>0)
            out['decision'].append(dict(**key,rule=rule,ref=ref,ready=ready,names=names,gain=float(sum(gain)/17),win=win))
    return z[frame.date.dt.year<=2016]


def gates(a):
    for (tag,rule,ref),t in a.groupby(['branch','rule','ref']):
        q=t.block.str.contains('Q')
        ok=t.ready==17
        wins=t.loc[q,'win'].sum()
        o=t.loc[~q,'win'].item()
        yield dict(branch=tag,rule=rule,ref=ref,wins=wins,outer=o,passed=int(wins*4>=q.sum()*3 and o),
            eligible=int(ok[q].sum()*4>=q.sum()*3 and ok[~q].item()))


def run(check):
    guard(789,check,789)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue786.py',
                    'tests/gl3v_gibrid/test_queue789.py'],check=True)
    out=dict(files=[],annual=[],detail=[],decision=[])
    prefixes=[branch(tag,yr,out) for tag,yr in cache621.ENDS.items()]
    np.testing.assert_array_equal(*prefixes)
    tables={k:pd.DataFrame(v) for k,v in out.items()}
    for key in ['detail','decision']:
        a=tables[key]
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    tables['gate']=pd.DataFrame(gates(tables['decision']))
    assert [len(x) for x in tables.values()]==[2,136,1530,144,16]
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
