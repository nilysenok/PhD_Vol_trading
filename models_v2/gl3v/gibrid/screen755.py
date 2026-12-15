"""K758. Support veto on either side of the calendar contrast."""
import subprocess
import sys
from hashlib import sha256
import pandas as pd
from .screen591 import ROOT,guard
from .screen753 import panels
from . import queue755 as r,cache621

DIR=ROOT/'early_755'


def gates(a):
    for (branch,h,form),part in a.groupby(['branch','h','form']):
        stats=dict(branch=branch,h=h,form=form)
        for key,x in [('plain',part[part['shift']==0].set_index('block').ready),
                      ('calendar',part.groupby('block').ready.min()),
                      ('joint',part.groupby('block').joint.min())]:
            q=x.index.str.contains('Q')
            stats[key]=x[q].sum()
            stats['outer'+key]=x[~q].item()
        yield dict(**stats,passed=int(stats['outerjoint'] and stats['joint']*4>=q.sum()*3))


def run(check):
    guard(753,check,755)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue755.py'],check=True)
    path=ROOT/'early_746'/'support.csv'
    assert sha256(path.read_bytes()).hexdigest()=='eda644d671cd29c809ce7ade9ece9e2750c4145f7facbe9587b507aff73c0ea6'
    old=pd.read_csv(path).set_index(['branch','block','h'],verify_integrity=True)
    records=[]
    seen=set()
    for tag,yr in cache621.ENDS.items():
        for block,names,start,s,days in panels(tag,yr):
            for h in r.c.H:
                key=(tag,block,h)
                prev=old.loc[key]
                seen.add(key)
                for d in r.measure(days,start,s.max(),h,int(prev.active)):
                    records.append(dict(branch=tag,block=block,h=h,**d))
    assert seen==set(old.index)
    a=pd.DataFrame(records)
    b=pd.DataFrame(gates(a))
    assert len(a)==486 and len(b)==18
    assert a[a.block.str.startswith('2015Q')].groupby(['block','h','shift']).sha256.nunique().eq(1).all()
    DIR.mkdir(exist_ok=True)
    for name,value in [('support',a),('gate',b)]:
        raw=value.to_csv(index=False).encode()
        dst=DIR/(name+'.csv')
        if check:
            assert dst.read_bytes()==raw
        else:
            with dst.open('xb') as f:
                f.write(raw)
        print(name,len(value),sha256(raw).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
