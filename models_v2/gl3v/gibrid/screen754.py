"""K757. Check support on dates separately before Brier evaluation."""
import sys
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen753 import panels
from . import queue744 as c,queue753 as f,queue754 as r,cache621

DIR=ROOT/'early_754'


def score(key,out,stream,s,names,valid,v,target,prob,outer):
    w=valid/np.maximum(1,valid.sum(1,keepdims=True))
    w/=w.sum()
    ws=w.sum(1)>0
    month=c.month(s).astype(str)
    groups=[]
    if outer:
        for i,name in enumerate(names):
            groups.append(('ticker',name,(np.arange(17)==i)[None,:]))
        for m in np.unique(month[ws]):
            groups.append(('month',m,(month==m)[:,None]))
    for j,phase in enumerate(f.PHASES):
        brier,err=r.losses(prob,target,j)
        truth=target[:,:,j]
        dates,ix=np.unique(v[valid],return_inverse=True)
        for k,rule in enumerate(r.RULES):
            meta=dict(**key,phase=phase,rule=rule)
            payload=prob[k,:,:,j].astype('<f8').tobytes()
            stream.extend(payload)
            gain=w*(brier[2]-brier[k])
            tot=gain.sum()
            after=tot-np.bincount(ix,weights=gain[valid])
            flips=(np.sign(tot)*after< -1.e-12).sum() if abs(tot)>1.e-12 else 0
            val=w*brier[k]
            out['ledger'].append(dict(**meta,brier=val.sum(),err=(w*err[k]).sum(),
                               positive=val[truth].sum(),negative=val[~truth].sum(),
                               flips=flips,sha256=sha256(payload).hexdigest()))
            for axis,name,mask in groups:
                ww=w*mask
                out['groups'].append(dict(**meta,axis=axis,key=name,brier=(ww*brier[k]).sum()/ww.sum(),
                                          err=(ww*err[k]).sum()/ww.sum()))


def prepare(tag,yr,out,release,stream):
    for block,names,start,s,days in panels(tag,yr):
        old=[a[a<start] for a in days]
        tags,probs=r.issue(days,s,start)
        sha=sha256(tags.astype('u1').tobytes()).hexdigest()
        for h in c.H:
            key=dict(branch=tag,block=block,h=h)
            train=min(len(a)-h for a in old)
            valid,v,_=[np.stack(b,axis=-1) for b in zip(*(c.dates(s,a,h) for a in days))]
            minimum=valid.sum(0).min()
            prior=r.marks(np.unique(np.concatenate([a[h:] for a in old])))
            yes=r.marks(v)
            prob=probs[h]
            assert prob.min()>=0 and prob.sum(-1).max()<=1+1.e-14
            for i,phase in enumerate(f.PHASES):
                pos=yes[:,:,i]&valid
                neg=~yes[:,:,i]&valid
                a=len(np.unique(v[pos]))
                b=len(np.unique(v[neg]))
                signal=prob[4,:,:,i]
                out['support'].append(dict(**key,phase=phase,sha256=sha,train=train,personal=minimum,n=valid.sum(),
                    positive=pos.sum(),negative=neg.sum(),yesdates=a,nodates=b,minyes=pos.sum(0).min(),
                    oldyes=prior[:,i].sum(),weak=int(train>=22 and min(minimum,a,b)>0),
                    mean=signal.mean(),square=(signal**2).mean()))
            if release:
                score(key,out,stream,s,names,valid,v,yes,prob,block==str(yr))


def gates(data):
    for (branch,h,phase),a in data.groupby(['branch','h','phase']):
        q=a.block.str.contains('Q')
        wins=a.loc[q,'weak'].sum()
        outer=a.loc[~q,'weak'].item()
        yield dict(branch=branch,h=h,phase=phase,weakwins=wins,weakouter=outer,
                   weak=int(outer and wins*4>=q.sum()*3))


def validate(a,g):
    for name,df,digest in [
        ('support',a,'1c274091c96fca376bbb7b25263c9e0184dd5428356a60bbc4157c8c64ead8af'),
        ('gate',g,'27fe14ac4a5f0d747370f3650abdbd45a271362847f4bc17fa1d78c675816a38')]:
        path=ROOT/'early_753b'/(name+'.csv')
        assert sha256(path.read_bytes()).hexdigest()==digest
        old=pd.read_csv(path,float_precision='round_trip')
        for k in df:
            if k in ('mean','square'):
                assert (abs(df[k]-old[k])<=1.e-11*np.minimum(1,np.minimum(abs(df[k]),abs(old[k])))).all()
            else:
                assert old[k].equals(df[k]),k


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h,phase),b in a.groupby(['branch','h','phase']):
        w=z[(z.branch==branch)&(z.h==h)&(z.phase==phase)]
        rows=support[(support.branch==branch)&(support.h==h)&(support.phase==phase)]
        for rule,controls in [('E','AW'),('U','AEW'),('H','AEWU')]:
            wins=rows.set_index('block').weak.astype(bool)
            names=True
            for field in ('err','brier'):
                v=b.pivot(index='block',columns='rule',values=field)
                t=w.pivot(index='key',columns='rule',values=field)
                wins &= v[rule]+1.e-12<v[list(controls)].min(axis=1)
                names=names&(t[rule]+1.e-12<t[list(controls)].min(axis=1))
            q=wins.index.str.contains('Q')
            passed=wins[q].sum()*4>=q.sum()*3 and wins[~q].item() and names.sum()>=9
            yield dict(branch=branch,h=h,phase=phase,rule=rule,wins=wins[q].sum(),outer=int(wins[~q].item()),
                       names=names.sum(),passed=int(passed))


def run(check,release):
    guard(753,check,754)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue754.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=18 or not gate.weak.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('support','ledger','groups')}
    stream=bytearray()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    support=result['support']
    result['gate']=pd.DataFrame(gates(support))
    assert len(support)==162 and len(result['gate'])==18
    validate(support,result['gate'])
    files={}
    if release:
        assert result['gate'].weak.eq(1).all()
        a=result['ledger']
        assert len(a)==810 and a[a.block.str.startswith('2015Q')].groupby(['block','h','phase','rule']).sha256.nunique().eq(1).all()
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
