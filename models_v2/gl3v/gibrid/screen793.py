"""K796. Leave a recipient out, early history only."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen774 import sha
from .screen791 import primary
from . import pair591 as p,cache621,queue791 as r,queue792 as exact,queue793 as donor
from . import queue746 as trainer,screen769

DIR=ROOT/'early_793'


def branch(tag,yr,out,old792):
    frame,z,_=primary(tag,yr)
    bases,_=cache621.load(tag)
    names=sorted(frame.ticker.unique())
    dates=np.unique(frame.date.to_numpy('datetime64[D]'))
    history={h:[] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[(dates>=start)&(dates<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        data=np.zeros((len(s),17,4),dtype='<i8')
        src=np.zeros((len(s),17,23),dtype='datetime64[D]')
        for j,(name,g) in enumerate(frame.groupby('ticker',sort=True)):
            d=g.date.to_numpy('datetime64[D]')
            x=z[g.index]
            data[:,j],src[:,j]=r.query(d,x,s)
            for pos in [0,len(s)-1]:
                prefix=d<s[pos]
                a,v=r.query(d[prefix],x[prefix],s[[pos]])
                np.testing.assert_array_equal(a[0],data[pos,j])
                np.testing.assert_array_equal(v[0],src[pos,j])
        code=sha(data)
        level=bases[tag,1,str(b)]['B']
        np.testing.assert_array_equal(level,p.query(panel,s,names)['B'])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            info,varied,state=r.eligible([t[:6] for t in old],start)
            if state is not None:
                i,z0,days,ratio=state
                raw,Y,F=map(np.concatenate,list(zip(*old))[6:])
                assert np.array_equal(Y/F,ratio)
                assert np.array_equal(r.transform(np.column_stack([np.ones_like(raw),raw])),z0)
                state=(i,raw,days,Y,F)
            exact.describe(key,names,state,old792)
            donor.describe(key,names,state,out)
            y,v=p.labels(panel,s,names,h)
            mask=trainer.trainmask(names,y,v)&(data[...,0]>0)
            ready=int(((y>0)&(data[...,0]>0)).any(axis=0).sum())
            out['support'].append(dict(**key,**info,ready=ready,varied=varied,
                active=int(state is not None and varied==2 and ready==17),sha256=code))
            if str(b)!=str(yr):
                d,i=np.where(mask)
                assert ((v[mask]>s[d])&(v[mask]<=end)).all()
                old.append((s[d],v[mask],i,r.transform(data[mask]),src[mask],y[mask]/xp[mask],
                            data[mask][:,2:],y[mask],xp[mask]))
        print(tag,b,flush=True)


def run(check):
    guard(792,check,793)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue791.py',
                    'tests/gl3v_gibrid/test_queue792.py','tests/gl3v_gibrid/test_queue793.py'],check=True)
    out=dict(detail=[],summary=[],support=[])
    old792=dict(detail=[],summary=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out,old792)
    support=pd.DataFrame(out.pop('support'))
    for k,t,expected in [('support',support,'70746ce4025aba85cc842e2a18d80d3d4f419727578bfe9f12f03c328d4c6080'),
                         ('gate',pd.DataFrame(screen769.gates(support)),'7e24ff2bb77611d7f5422574cce9eee92d40b51c7ad7ccb05aab9c6d424da6e5')]:
        data=t.to_csv(index=False).encode()
        assert sha256(data).hexdigest()==expected and (ROOT/'early_791'/(k+'.csv')).read_bytes()==data
    earlier={k:pd.DataFrame(v,dtype=object) for k,v in old792.items()}
    earlier['gate']=pd.DataFrame(exact.gates(earlier['summary']))
    for k,expected in zip(['detail','summary','gate'],[
            'a3269865c348de44c828bc50cf011c06e947115228280cccc0ab09ebb28bcded',
            'aba51f1359fac85f25a6861aac96ce94e9bf3210c2aab156a788ea1eb0f1beae',
            '1124637c8246f11acd5e9aa2b7b16a1b2d0998aff2acf51329f2f33bdc43cbb9']):
        data=earlier[k].to_csv(index=False).encode()
        assert sha256(data).hexdigest()==expected and (ROOT/'early_792'/(k+'.csv')).read_bytes()==data
    tables={k:pd.DataFrame(v,dtype=object) for k,v in out.items()}
    for a in tables.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    tables['gate']=pd.DataFrame(donor.gates(tables['summary']))
    assert [len(x) for x in tables.values()]==[3672,216,24]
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
