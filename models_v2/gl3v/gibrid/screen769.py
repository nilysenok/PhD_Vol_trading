"""K772. No scoring. Check peer timing and date weights before transfer."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen768 import sha
from . import queue746 as prev,cache621,queue768 as x,queue769 as r,cache768,pair591 as p

DIR=ROOT/'early_769'


def inputs():
    path=ROOT/'early_768'
    for k,d in [('files','48f7416cfb3bfab5605383761ecfddbbff3de6e4f2fae07ee607a3a1e07b31e6'),
                ('support','2dc824267f25e8a4badde12af1efc04095a8f796606fddbe821bb84ebbb71cad'),
                ('gate','b40ea2d9eb1f68a861331dbee75556c49e5d524b77fedb3c8a710db8beb76f3a')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.loc[g.signal=='d','fpassed'].eq(1).all()
    return pd.read_csv(path/'support.csv')


def queries(frame,s,rows,ref):
    z=x.query(frame,rows,s)
    code=sha(z)
    assert len(ref)==9 and ref.sha256.eq(code).all()
    feat=r.features(z)
    for pos in (0,-1):
        a=frame[frame.date<pd.Timestamp(s[pos])]
        cut=x.query(a.reset_index(drop=True),rows[a.index],s[[pos]])
        assert np.array_equal(cut,z[[pos]]) and np.array_equal(r.features(cut),feat[[pos]])
    return z,feat,sha(feat)


def branch(tag,yr,ref,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    rows=cache768.load(tag)
    history={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        f=frame[frame.date<=pd.Timestamp(end)]
        prior=ref[(ref.branch==tag)&(ref.block==str(b))]
        z,feat,code=queries(frame,s,rows,prior)
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            rec=prior[(prior.h==h)&(prior.signal=='d')].iloc[0]
            assert prev.support(old,start)['n']==rec.n
            y,v=p.labels(f,s,names,h)
            assert bases[tag,h,str(b)]['XP'].shape==y.shape
            for i,name in enumerate(names):
                d=f[f.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            dates=set()
            ready=live=0
            for j,past in enumerate(r.by_name(old,start)):
                fields,t=r.profile(past,feat[:,j],y[:,j])
                dates.update(t.tolist())
                live+=int(fields['n']>=2)
                ready+=int(fields['eligible']>0)
                out['personal'].append(dict(**key,ticker=names[j],**fields,sha256=code))
            active=rec.strict and len(dates)>=22 and live==ready==17
            out['support'].append(dict(**key,days=len(dates),names=live,ready=ready,active=int(active)))
            if str(b)!=str(yr):
                old.append(r.sample(names,s,y,v,z,feat,end+np.timedelta64(1,'D')))


def gates(data):
    for (tag,h),df in data.groupby(['branch','h']):
        q=df.block.str.contains('Q')
        wins=df.loc[q,'active'].sum()
        outer=df.loc[~q,'active'].item()
        yield dict(branch=tag,h=h,wins=wins,outer=outer,passed=int(wins*4>=q.sum()*3 and outer))


def run(check):
    guard(768,check,769)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue769.py'],check=True)
    ref=inputs()
    out=dict(personal=[],support=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        same=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[918,54,6]
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
