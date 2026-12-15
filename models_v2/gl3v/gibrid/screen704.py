"""K707. Support gate before fitting."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from . import queue704 as g, queue703 as old, queue687 as prev, cache621
from .screen686 import blocks

DIR=ROOT/'early_704'


def features(tag,yr,panel,data):
    days=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=days[days>=np.datetime64('2015-01-01')]
    names=sorted(panel.ticker.unique())
    xp=np.concatenate([np.stack([data[tag,h,str(b)]['XP'] for h in prev.H],2)
                       for b in blocks(yr)])
    state=old.data(panel,names)
    parts=[old.query(state,names,name,days,xp[:,i]) for i,name in enumerate(names)]
    q,c=(np.stack(arr,1) for arr in list(zip(*parts))[:2])
    return names,days,xp,q,c


def branch(tag,yr,panel,data,checkpoints=None):
    names,days,xp,q,c=features(tag,yr,panel,data)
    if checkpoints is not None:
        for (year,h,name),digest in checkpoints.items():
            ix=days.astype('datetime64[Y]')==np.datetime64(str(year))
            buf=c[ix,names.index(name),prev.H.index(h)].tobytes()
            if sha256(buf).hexdigest()!=digest:
                raise ValueError('states')
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        before=days<start
        ask=(~before)&(days<=end)
        prefix=panel[panel.date<pd.Timestamp(start)]
        v,y=prev.calendar(prefix,names,days[before],start,True)
        for j,h in enumerate(prev.H):
            for row in g.audit(v[:,:,j],y[:,:,j],q[before,:,j],c[before,:,j],
                               xp[before,:,j],c[ask,:,j],names):
                yield dict(branch=tag,block=str(b),h=h,**row)


def run(check):
    guard(702,check,704)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',
                    'tests/gl3v_gibrid/test_queue703.py','tests/gl3v_gibrid/test_queue704.py'],check=True)
    ref=pd.read_csv(ROOT/'early_703/coverage.csv').set_index(['branch','year','h','ticker'])
    if len(ref)!=306 or not ref.index.is_unique:
        raise ValueError('hash coverage')
    rows=[]
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        rows.extend(branch(tag,yr,source(f'{yr}-12-31'),data,ref.loc[tag].sha256.to_dict()))
    frame=pd.DataFrame(rows)
    gate=pd.DataFrame(g.decisions(frame))
    assert len(frame)==918 and len(gate)==6
    DIR.mkdir(exist_ok=True)
    for f,arr in [('support',frame),('gate',gate)]:
        path=DIR/(f+'.csv')
        packet=arr.to_csv(index=False).encode()
        if check:
            if path.read_bytes()!=packet:
                raise ValueError(f)
        else:
            with path.open('xb') as dst:
                dst.write(packet)
        print(f,sha256(packet).hexdigest())
    print(gate.to_string(index=False))
    print('WAIT' if gate.passed.all() else 'STOP')


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('only support')
    run('--check' in sys.argv)
