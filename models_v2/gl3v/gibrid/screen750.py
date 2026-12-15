"""K753. Support only. No scored forecasts."""
import sys
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import queue742 as g,queue743 as r,queue750 as z,cache621

DIR=ROOT/'early_750'


def digest(a):
    return sha256(a.astype('<i8').tobytes()).hexdigest()


def panels(tag,yr):
    archive={h:[] for h in (1,5,22)}
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    tape={}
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
                assert np.array_equal(a[[j]],g.observe(prefix,s[[j]],name=='IRAO'))
            raw.append(a)
        raw=np.stack(raw,axis=1)
        market=z.market(raw)
        yield key,start,names,s,raw,market,tape,archive,panel
        if str(b)!=str(yr):
            tape.update(zip(s,market[:,2]))
            for h in archive:
                archive[h].append(g.paths(panel,names,s,h,raw)[1])


def prepare(tag,yr,out):
    for key,start,names,s,raw,market,tape,archive,panel in panels(tag,yr):
        out['market'].append(dict(**key,days=len(s),min_ready=market[:,0].min(),max_ready=market[:,0].max(),
                                  sets=len(np.unique(market[:,1])),sha256=digest(market)))
        out['masks'].append(dict(**key,sha256=digest(raw)))
        ready=(raw[:,:,0]>0)&(market[:,2,None]>0)
        for h in (1,5,22):
            if key['block']!='2014':
                past=r.history(archive,h,start)
                for base in 'RO':
                    a=z.classify(past,base,raw,tape,start)
                    k=dict(**key,h=h,base=base)
                    out['signatures'].append(dict(**k,sha256=digest(a)))
                    for i,name in enumerate(names):
                        out['support'].append(dict(**k,ticker=name,**z.summarize(a[:,i],ready[:,i])))
                    out['support'].append(dict(**k,ticker='all',**z.summarize(a.reshape(-1,11),ready.ravel())))
            masks,_=g.paths(panel,names,s,h,raw)
            for i,name in enumerate(names):
                out['coverage'].append(dict(**key,h=h,ticker=name,requests=len(s),
                                       **{k:m[:,i].sum() for k,m in masks.items()}))


def gates(data):
    for (branch,h,base),a in data.groupby(['branch','h','base']):
        ok=a[a.ticker!='all'].groupby('block').l5.min()>0
        diff=a[a.ticker=='all'].set_index('block')[['AD_days','AM_days','DM_days']]
        ok &= (diff>0).all(axis=1)
        q=ok.index.str.contains('Q')
        wins=ok[q].sum()
        outer=int(ok[~q].item())
        yield dict(branch=branch,h=h,base=base,wins=wins,outer=outer,passed=int(outer and wins*4>=q.sum()*3))


def run(check):
    guard(750,check,750)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue750.py'],check=True)
    out={k:[] for k in ('masks','coverage','market','signatures','support')}
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for key,digest in [('masks','1f56eda48b329ce05eb1917f97ca17cf6abfc9fab8f7ff1095597d0d47c24146'),
                       ('coverage','f60f920f0c1659fda36c43f3503ef6a718f107bfcb7ec595da7bc7f9b7ed948a')]:
        payload=result.pop(key).to_csv(index=False).encode()
        if sha256(payload).hexdigest()!=digest or (ROOT/'early_742'/(key+'.csv')).read_bytes()!=payload:
            raise ValueError(key)
    result['gate']=pd.DataFrame(gates(result['support']))
    assert len(result['gate'])==12 and len(result['support'])==1944
    a=result['signatures']
    assert len(a)==108 and a[a.block.str.startswith('2015Q')].groupby(['block','h','base']).sha256.nunique().eq(1).all()
    DIR.mkdir(exist_ok=True)
    for k,frame in result.items():
        data=frame.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(k,len(data),sha256(data).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
