"""K782. Measure local sensitivity with receipts and outcomes on the same axis."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import blocks
from .screen774 import sha
from . import screen778 as before,queue777 as clock,cache621,queue778 as feed,queue779 as r,pair591 as p

DIR=ROOT/'early_779'


def inputs():
    items={'files':'0b24cb0f6ccb00d664d97bb8d40673e45964a92e6e2d7eabe2cc0d782fa3094a',
           'blocks':'89037f99c18a676f5a228630638d98cf97757e67387e2e091e59346e639ecfed',
           'profiles':'b38cc19f47f4a50dcfaca69163cfb42a164b01748f5e8c07e97d9ed9a4bb5370',
           'gate':'1102bc911be8b3b42b57d8d93072c1e2a47ba6c2f23427fb3086eced283679fc'}
    for k,d in items.items():
        assert sha256((before.DIR/(k+'.csv')).read_bytes()).hexdigest()==d
    return (pd.read_csv(before.DIR/'files.csv').set_index('branch'),
            pd.read_csv(before.DIR/'blocks.csv').set_index(['branch','block']),before.inputs())


def branch(tag,yr,ref,records):
    files,old,prior=ref
    panel,names,dates,rv,issue,rows=before.read(tag,yr,prior)
    z=feed.measures(rows)
    assert sha(z)==files.loc[tag,'sha256']
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        at=np.flatnonzero((dates>=start)&(dates<=end))
        w=feed.windows(rv,rows,at)
        u=feed.summary(w,z)
        assert before.digest(w,u)==old.loc[(tag,str(b)),'sha256']
        for pos in (0,-1):
            cut=at[pos]
            short=np.stack([clock.receipts(dates[:cut],name,rv[:cut,i],issue[:cut,i])[2]
                            for i,name in enumerate(names)],axis=1)
            assert np.array_equal(short,rows[:cut])
            prefix=feed.windows(rv[:cut],short,[cut])
            np.testing.assert_array_equal(prefix,w[[pos]])
            np.testing.assert_array_equal(feed.summary(prefix,feed.measures(short)),u[[pos]])
        f=panel[panel.date<=pd.Timestamp(end)]
        for col,h in enumerate(clock.H,1):
            y,v=p.labels(f,dates[at],names,h)
            for i,name in enumerate(names):
                g=f[f.ticker==name]
                d=g.date.to_numpy('datetime64[D]')
                ix=d.searchsorted(dates[at])
                ok=(ix+h<len(d))&(dates[at]==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(ok,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[ok]+h],v[ok,i])
                assert np.array_equal(g.rv.to_numpy()[ix[ok]+h],y[ok,i])
            key=dict(branch=tag,block=str(b),h=h)
            records.extend(dict(**key,**a) for a in r.records(names,dates[:at[-1]+1],at,w,z,u,y,v,issue[at,:,col]))
        print(tag,b,flush=True)


def run(check):
    guard(777,check,779)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q']+
                   [f'tests/gl3v_gibrid/test_queue{n}.py' for n in (777,778,779)],check=True)
    ref=inputs()
    records=[]
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,records)
    a=pd.DataFrame(records)
    gate=pd.DataFrame(r.gates(a))
    assert len(a)==8748 and len(gate)==162
    same=a[a.block.str.startswith('2015Q')].drop(columns='branch')
    assert len(same.drop_duplicates())*2==len(same)
    DIR.mkdir(exist_ok=True)
    for k,frame in [('gradient',a),('gate',gate)]:
        payload=frame.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(frame),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
