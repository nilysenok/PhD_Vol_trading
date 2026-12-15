"""K747. Calendar only. Gate availability before computing Brier scores."""
import sys
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue744 as r,cache621

DIR=ROOT/'early_744'


def score(key,out,stream,s,names,valid,v,target,prob,tail,outer):
    w=valid/np.maximum(1,valid.sum(1,keepdims=True))
    w/=w.sum()
    ws=w.sum(1)>0
    month=r.month(s).astype(str)
    groups=[]
    if outer:
        for i,name in enumerate(names):
            groups.append(('ticker',name,(np.arange(len(names))==i)[None,:]))
        for m in np.unique(month[ws]):
            groups.append(('month',m,(month==m)[:,None]))
    for signal,y,P in zip('GMF',target,prob):
        z=(y==1)*1-(y==2)*1
        x=P[:,:,:,1]-P[:,:,:,2]
        base=(z-x[2])**2
        for rule,a,b,t in zip('AEWUH',P,x,tail):
            brier=((a-np.eye(4)[y])**2).sum(-1)
            err=(b-z)**2
            c=w*(base-err)
            values,idx=np.unique(v[valid],return_inverse=True)
            after=c.sum()-np.bincount(idx,weights=c[valid])
            sign=lambda p: (p>1.e-12)*1-(p< -1.e-12)*1
            meta=dict(**key,signal=signal,rule=rule)
            payload=a.astype('<f8').tobytes()
            stream.extend(payload)
            out['ledger'].append(dict(**meta,brier=(w*brier).sum(),err=(w*err).sum(),
                flat=(w*(z==0)).sum(),wrong=(w*(b*z< -1.e-12)).sum(),
                cost=(w*(z==0)*b*b).sum(),changed=(np.abs(b-x[2])>1.e-12).sum(),
                flips=(sign(after)!=sign(c.sum())).sum(),tail=t,sha256=sha256(payload).hexdigest()))
            for axis,k,group in groups:
                ww=w*group
                out['groups'].append(dict(**meta,axis=axis,key=k,brier=(ww*brier).sum()/ww.sum(),
                                          err=(ww*err).sum()/ww.sum()))


def prepare(tag,yr,out,release,stream):
    frame=source(f'{yr}-12-31')[['ticker','date']]
    names=sorted(frame.ticker.unique())
    days=[frame.loc[frame.ticker==i,'date'].to_numpy('datetime64[D]').astype(int) for i in names]
    assert len(names)==17 and all(np.all(np.diff(x)>0) for x in days)
    axis=np.unique(np.concatenate(days))
    for block in blocks(yr):
        start,end=[int(np.datetime64(u,'D').astype(int)) for u in (block.start_time,block.end_time)]
        s=axis[(axis>=start)&(axis<=end)]
        x=[a[a<=end] for a in days]
        if release:
            probs,tails=r.issue(x,s,start)
        for h in r.H:
            key=dict(branch=tag,block=str(block),h=h)
            train=min(max(0,(a<start).sum()-h) for a in x)
            valid,v,target=[np.stack(b,axis=-1) for b in zip(*(r.dates(s,a,h) for a in x))]
            minimum=valid.sum(0).min()
            out['support'].append(dict(**key,train=train,personal=minimum,n=valid.sum(),
                                       active=int(train>=22 and minimum>0)))
            if release:
                score(key,out,stream,s,names,valid,v,target,probs[h],tails[h],str(block)==str(yr))


def gates(support):
    for (branch,h),a in support.groupby(['branch','h']):
        q=a.block.str.contains('Q')
        wins=a[q].active.sum()
        outer=a[~q].active.item()
        yield dict(branch=branch,h=h,wins=wins,outer=outer,passed=int(outer and 4*wins>=3*q.sum()))


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h,signal),b in a.groupby(['branch','h','signal']):
        w=z[(z.branch==branch)&(z.h==h)&(z.signal==signal)]
        wins=support[(support.branch==branch)&(support.h==h)].set_index('block').active.astype(bool)
        names=True
        for field in ('err','brier'):
            val=b.pivot(index='block',columns='rule',values=field)
            wins &= val.H+1.e-12<val[['A','E','W']].min(axis=1)
            t=w.pivot(index='key',columns='rule',values=field)
            names=names&(t.H+1.e-12<t.W)
        q=wins.index.str.contains('Q')
        passed=wins[q].sum()*4>=q.sum()*3 and wins[~q].item() and names.sum()>=9
        yield dict(branch=branch,h=h,signal=signal,wins=wins[q].sum(),outer=int(wins[~q].item()),
                   names=names.sum(),passed=int(passed))


def run(check,release):
    guard(744,check,744)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue744.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('support','ledger','groups')}
    stream=bytearray()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    support=result['support']
    result['gate']=pd.DataFrame(gates(support))
    assert len(support)==54 and len(result['gate'])==6
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==810 and a[a.block.str.startswith('2015Q')].groupby(['block','h','signal','rule']).sha256.nunique().eq(1).all()
        result['decision']=pd.DataFrame(decisions(a,result['groups'],support))
        files['storage.txt']=f'<f8 C {len(stream)} {sha256(stream).hexdigest()}\n'.encode()
    files.update({k+'.csv':a.to_csv(index=False).encode() for k,a in result.items()})
    DIR.mkdir(exist_ok=True)
    for k,data in files.items():
        path=DIR/k
        if check or release and k in ('support.csv','gate.csv'):
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(k,len(data),sha256(data).hexdigest())
    return stream


if __name__=='__main__':
    if '--stream' in sys.argv:
        assert {'--release','--check'}<=set(sys.argv)
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            data=run(True,True)
            assert (DIR/'storage.txt').read_text()==f'<f8 C {len(data)} {sha256(data).hexdigest()}\n'
            out.write(data)
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
