"""K746. Timing only. Gate availability before computing Brier scores."""
import sys
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue742 as g,queue743 as r,cache621

DIR=ROOT/'early_743'


def prepare(tag,yr,out,release,stream):
    archive={h:[] for h in (1,5,22)}
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in [pd.Period('2014',freq='Y')]+blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        key=dict(branch=tag,block=str(b))
        raw=[]
        for name in names:
            sub=panel[panel.ticker==name]
            a=g.observe(sub,s,name=='IRAO')
            for j in [0,len(s)-1]:
                prefix=sub[sub.date<pd.Timestamp(s[j])]
                short=g.observe(prefix,s[[j]],name=='IRAO')
                assert np.array_equal(a[[j]],short)
            raw.append(a)
        raw=np.stack(raw,axis=1)
        out['masks'].append(dict(**key,sha256=sha256(raw.astype('<i8').tobytes()).hexdigest()))
        for h in (1,5,22):
            k=dict(**key,h=h)
            active=str(b)!='2014'
            if active:
                past=r.history(archive,h,start)
                slow=r.history(archive,22,start)
                if release:
                    predicted={u:list(r.issue(past,slow,u,raw)) for u in 'RO'}
            masks,packet=g.paths(panel,names,s,h,raw)
            for i,name in enumerate(names):
                out['coverage'].append(dict(**key,h=h,ticker=name,requests=len(s),
                                       **{k:m[:,i].sum() for k,m in masks.items()}))
            if active:
                m=masks['valid'].sum(0).min()
                for signal in 'FDW':
                    for mode in 'TJ':
                        data=r.training(slow if mode=='T' else past,signal)
                        out['support'].append(dict(**k,signal=signal,mode=mode,**data,
                                                  personal=m,active=int(r.available(data) and m>0)))
                if release:
                    for base,issued in predicted.items():
                        r.score(issued,base,masks['valid'],packet,names,str(b)==str(yr),k,out,stream)
            if str(b)!=str(yr):
                archive[h].append(packet)


def gates(a):
    for (branch,h,signal,mode),b in a.groupby(['branch','h','signal','mode']):
        q=b.block.str.contains('Q')
        wins=b[q].active.sum()
        outer=b[~q].active.item()
        yield dict(branch=branch,h=h,signal=signal,mode=mode,wins=wins,outer=outer,
                   passed=int(outer and wins*4>=q.sum()*3))


def decisions(ledger,groups,support):
    for (branch,h),a in ledger.groupby(['branch','h']):
        w=groups[(groups.branch==branch)&(groups.h==h)&(groups.axis=='ticker')]
        for x in 'FDW':
            sides=support[(support.branch==branch)&(support.h==h)&(support.signal==x)]
            win=sides.groupby('block').active.min().astype(bool)
            own=w[w.rule.eq(x+'T')]
            assert len(own)==34
            better=own[['gain_end','gain_both']].gt(1.e-12).all(axis=1)
            count=better.groupby(own.key).all().sum()
            for base,b in a.groupby('base'):
                sub=b[b.rule.eq(x+'T')].set_index('block')
                win &= sub.theta>0
                for field in ('end','both'):
                    v=b.pivot(index='block',columns='rule',values=field)
                    win &= v[x+'T']+1.e-12<v[['U',x+'J']].min(axis=1)
            q=win.index.str.contains('Q')
            passed=win[q].sum()*4>=q.sum()*3 and win[~q].item() and count>=9
            yield dict(branch=branch,h=h,signal=x,wins=win[q].sum(),outer=int(win[~q].item()),
                       names=count,passed=int(passed))


def run(check,release):
    guard(741,check,743)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue742.py',
                    'tests/gl3v_gibrid/test_queue743.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=36 or not gate.passed.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('masks','coverage','support','ledger','groups')}
    stream=bytearray()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    for key,digest in [('masks','1f56eda48b329ce05eb1917f97ca17cf6abfc9fab8f7ff1095597d0d47c24146'),
                       ('coverage','f60f920f0c1659fda36c43f3503ef6a718f107bfcb7ec595da7bc7f9b7ed948a')]:
        payload=result.pop(key).to_csv(index=False).encode()
        if sha256(payload).hexdigest()!=digest or (ROOT/'early_742'/(key+'.csv')).read_bytes()!=payload:
            raise ValueError(key)
    support=result['support']
    result['gate']=pd.DataFrame(gates(support))
    assert len(support)==324 and len(result['gate'])==36
    print(result['gate'].passed.sum())
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==756 and a[a.block.str.startswith('2015Q')].groupby(['block','h','base','rule']).sha256.nunique().eq(1).all()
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
