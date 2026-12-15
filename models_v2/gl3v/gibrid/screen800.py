"""K803. Only past responses for estimation. Support before pricing."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen762 import read
from .screen686 import blocks
from .screen774 import sha
from . import cache621,queue799 as track,queue800 as r
from . import pair591 as p,queue746 as prev,screen769

DIR=ROOT/'early_800'


def branch(tag,yr,out,release=None):
    ref=ROOT/'early_799'
    for k,expected in [('blocks','c29efc09a0f5e7682ab1cdb0020a6046ac894cd69e63776d970a1e66e14c8547'),
                       ('gate','0b3cc48f3d264c862d0b3bf510135ad2dd985aeb4209eb0f330c91e3761acdbb')]:
        assert sha256((ref/(k+'.csv')).read_bytes()).hexdigest()==expected
    g=pd.read_csv(ref/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all()
    op=pd.read_csv(ref/'blocks.csv',dtype={'block':str}).set_index(['branch','block','h'])
    bases,_=cache621.load(tag)
    panel,inputs=read(f'{yr}-12-31')
    names=sorted(panel.ticker.unique())
    dates=np.unique(panel.date.to_numpy('datetime64[D]'))
    axis=dates[dates>=np.datetime64('2014-10-01')]
    spans={}
    for b in [pd.Period('2014Q4')]+blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        ix=np.flatnonzero((axis>=start)&(axis<=end))
        spans[str(b)]=start,end,ix
    raw=np.empty((len(axis),17,44),dtype='<i8')
    for j,name in enumerate(names):
        d=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
        bars=inputs[name]
        raw[:,j]=track.query(d,track.measure(bars,d),axis)
        for start,end,ix in spans.values():
            for pos in ix[[0,-1]]:
                day=axis[pos]
                before=d[d<day]
                x=bars[bars.timestamp<pd.Timestamp(day)]
                a=track.query(before,track.measure(x,before),axis[[pos]])
                np.testing.assert_array_equal(a[0],raw[pos,j])
    history={h:[] for h in track.H}
    for b,(start,end,ix) in spans.items():
        s=axis[ix]
        frame=panel[panel.date<=pd.Timestamp(end)]
        z=raw[ix]
        code=sha(z)
        ok=(z[:,:,22:]!=0).any(2)
        B=p.query(frame,s,names)['B']
        for pos in [0,len(s)-1]:
            x=frame[frame.date<pd.Timestamp(s[pos])]
            np.testing.assert_array_equal(B[pos],p.query(x,s[[pos]],names)['B'][0])
        assert (B>0).all() and np.isfinite(B).all()
        for h,old in history.items():
            key=dict(branch=tag,block=b,h=h)
            if b!='2014Q4':
                assert code==op.loc[(tag,b,h),'sha256']
                base=bases[tag,h,b]
                np.testing.assert_array_equal(base['B'],B)
                info,personal,details,states=r.prepare(old,start,names,h)
                out['personal'].extend(dict(**key,**a) for a in personal)
                out['residual'].extend(dict(**key,**a) for a in details)
                if release:
                    issued=release.issue(states,z,ok,names,h,base)
            y,v=p.labels(frame,s,names,h)
            if b!='2014Q4':
                ready=int(((y>0)&ok).any(axis=0).sum())
                out['support'].append(dict(**key,**info,ready=ready,active=int(bool(states) and ready==17),sha256=code))
                if release:
                    release.score(key,out,issued,names,s,y,v,frame,base,b==str(yr))
            if b!=str(yr):
                mask=prev.trainmask(names,y,v)&ok
                i,j=np.where(mask)
                assert ((v[mask]>s[i])&(v[mask]<=end)).all()
                old.append((s[i],v[mask],j,z[mask],y[mask]/B[mask] if release else np.zeros(len(i))))
        print(tag,b,flush=True)


def run(check,release=None):
    guard(798,check,800)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue798.py',
                    'tests/gl3v_gibrid/test_queue799.py','tests/gl3v_gibrid/test_queue800.py'],check=True)
    out=dict(personal=[],residual=[],support=[])
    if release:
        release.start(out)
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out,release)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        u=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(u)==2*len(u.drop_duplicates())
    result['gate']=pd.DataFrame(screen769.gates(result['support']))
    pre={'personal':918,'residual':5508,'support':54,'gate':6}
    assert all(len(result[k])==n for k,n in pre.items())
    if release:
        release.finish(result,check)
    DIR.mkdir(exist_ok=True)
    for key,t in result.items():
        path=DIR/(key+'.csv')
        data=t.to_csv(index=False).encode()
        if check or release and key in pre:
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(key,len(t),sha256(data).hexdigest())


if __name__=='__main__':
    if set(sys.argv[1:])-{'--check'}:
        raise ValueError('preflight only')
    run('--check' in sys.argv)
