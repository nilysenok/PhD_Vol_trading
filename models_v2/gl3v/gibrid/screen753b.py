"""K756. No loss evaluation, dates only after the S01 digest."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue744 as c,queue753 as f,cache621

from . import queue753b as high
from decimal import getcontext,Decimal
from pathlib import Path
DIR=ROOT/'early_753b'


def panels(tag,yr):
    frame=source(f'{yr}-12-31')[['ticker','date']]
    names=sorted(frame.ticker.unique())
    days=[frame.loc[frame.ticker==i,'date'].to_numpy('datetime64[D]').astype(int) for i in names]
    assert len(names)==17 and all(np.all(np.diff(x)>0) for x in days)
    axis=np.unique(np.concatenate(days))
    for block in blocks(yr):
        start,end=[int(np.datetime64(u,'D').astype(int)) for u in (block.start_time,block.end_time)]
        s=axis[(axis>=start)&(axis<=end)]
        yield str(block),names,start,s,[x[x<=end] for x in days]


def study(tag,yr,original,proof):
    for block,names,start,s,days in panels(tag,yr):
        old=[a[a<start] for a in days]
        for h,tags,mass,geometry,tail,overlap in high.design(days,s,start):
            key=dict(branch=tag,block=block,h=h)
            sha=sha256(tags.astype('u1').tobytes()).hexdigest()
            if block.startswith('2015Q'):
                checksum=sha256(mass.astype('<f8').tobytes()).hexdigest()
                assert proof.setdefault((block,h),checksum)==checksum
            mixed=((mass>Decimal('1e-12')).sum(-1)>1).sum()
            train=min(len(a)-h for a in old)
            print(tag,block,h,max(t[-1] for t in geometry),flush=True)
            valid,v,_=[np.stack(b,axis=-1) for b in zip(*(c.dates(s,a,h) for a in days))]
            minimum=valid.sum(0).min()
            active=int(train>=22 and minimum>0)
            original.append(dict(**key,train=train,personal=minimum,n=valid.sum(),active=active))
            earlier=np.unique(np.concatenate([a[h:] for a in old]))
            prior=f.flags(earlier)
            yes=f.flags(v)
            for i,(rank,without,rms,defect) in enumerate(geometry):
                pos=yes[:,:,i]&valid
                neg=~yes[:,:,i]&valid
                a=len(np.unique(v[pos]))
                b=len(np.unique(v[neg]))
                oldyes=prior[:,i].sum()
                weak=int(active and min(a,b)>0)
                strong=int(weak and min(a,oldyes)>=2 and rank==without+1 and rms>1.e-6)
                signal=mass[:,:,i]
                yield dict(**key,phase=f.PHASES[i],sha256=sha,train=train,personal=minimum,n=valid.sum(),
                           positive=pos.sum(),negative=neg.sum(),yesdates=a,nodates=b,minyes=pos.sum(0).min(),
                           oldyes=oldyes,rank=rank,without=without,rms=rms,mean=float(signal.mean()),square=float((signal**2).mean()),
                           tail=tail,mixed=mixed,overlap=overlap,weak=weak,strong=strong)


def gates(data):
    for (branch,h,phase),a in data.groupby(['branch','h','phase']):
        q=a.block.str.contains('Q')
        row=dict(branch=branch,h=h,phase=phase)
        for k in ('weak','strong'):
            wins=a.loc[q,k].sum()
            outer=a.loc[~q,k].item()
            row[k+'wins']=wins
            row[k+'outer']=outer
            row[k]=int(outer and wins*4>=q.sum()*3)
        yield row


def run(check):
    guard(753,check,753)
    card=ROOT/'kartochki/K756B_krug753.md'
    assert subprocess.check_output(['git','show','HEAD:docs/plany/gibrid/kartochki/K756B_krug753.md']).strip()==card.read_bytes().strip()
    getcontext().prec=56
    high.mp.dps=55
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue753.py','tests/gl3v_gibrid/test_queue753b.py'],check=True)
    old=[]
    proof={}
    a=pd.DataFrame([row for tag,yr in cache621.ENDS.items() for row in study(tag,yr,old,proof)])
    original=pd.DataFrame(old).to_csv(index=False).encode()
    assert sha256(original).hexdigest()=='541b182ed61ed9e1d45a6f4674ad6a851daedc1f7d1eba615a90ac966d2e0d7f'
    assert (ROOT/'early_744'/'support.csv').read_bytes()==original
    g=pd.DataFrame(gates(a))
    assert len(a)==162 and len(g)==18 and len(proof)==12
    DIR.mkdir(exist_ok=True)
    for k,data in [('support',a),('gate',g)]:
        orig=pd.read_csv(ROOT/'early_753'/(k+'.csv'),float_precision='round_trip')
        keys=[key for key in orig if key not in ('rms','mean','square','tail')]
        print('changed fields',k,(orig[keys]!=data[keys]).sum().sum())
        if k=='support':
            print('rms max abs',np.max(abs(orig.rms-data.rms)))
        path=DIR/(k+'.csv')
        payload=data.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(payload),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
