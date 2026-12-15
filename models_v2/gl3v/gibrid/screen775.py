"""K778. Audit availability and rank before evaluating any forecast."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen774 import sha,gates
from . import queue746 as prev,cache621,queue774 as x,queue775 as r,cache774

DIR=ROOT/'early_775'


def inputs():
    path=ROOT/'early_774'
    for k,d in [('files','e7c16febc8e16e6a9bd0f4e8ae3589b255c7d326228db13c0ee986ae037a4116'),
                ('support','4dfc006a3928c5308561c9fec98e43afc06e72d4286281b911cb9f27484cd380'),
                ('gate','6ac81b28fb789e8026d94a2a165f7de4f6b6b81aa6b38aaa78ca0f13b72ca545')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all() and g.fpassed.eq(1).all()
    return pd.read_csv(path/'support.csv')


def queries(frame,s,rows,ref):
    z=x.query(frame,rows,s)
    code=sha(z)
    assert len(ref)==9 and ref.sha256.eq(code).all()
    for pos in (0,-1):
        a=frame[frame.date<pd.Timestamp(s[pos])]
        cut=x.query(a.reset_index(drop=True),rows[a.index],s[[pos]])
        assert np.array_equal(cut,z[[pos]])
    return z,code


def branch(tag,yr,panel,rows,prior,out):
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    history={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        f=panel[panel.date<=pd.Timestamp(end)]
        ref=prior[(prior.branch==tag)&(prior.block==str(b))]
        z,code=queries(panel,s,rows,ref)
        geo={}
        for signal in x.KEYS:
            geo[signal]=True
            for strong in (0,1,2):
                obs=r.geometry(z.reshape(-1,55),signal,strong)
                if strong==2:
                    assert obs['rank']==obs['without'] and obs['rms']==0.
                else:
                    geo[signal]&=obs['rank']==obs['without']+1 and obs['rms']>1.e-6
                out['geometry'].append(dict(branch=tag,block=str(b),signal=signal,strong=strong,**obs))
        for h,arch in history.items():
            meta=prev.support(arch,start)
            y,v,parts=r.targets(f,s,names,h,rows)
            assert bases[tag,h,str(b)]['XP'].shape==y.shape
            xp=bases[tag,h,str(b)]['XP']
            current=r.sample(s,y,v,z,xp,parts,y>0)
            old=tuple(map(np.concatenate,zip(*arch))) if arch else None
            for side,data in [('old',old),('new',current)]:
                for rec in r.profile(data,names):
                    out['counts'].append(dict(branch=tag,block=str(b),h=h,side=side,**rec))
            for q,signal in enumerate(x.KEYS):
                key=dict(branch=tag,block=str(b),h=h,signal=signal)
                parent=ref[(ref.h==h)&(ref.signal==signal)].iloc[0]
                nz=(y>0)&(z[...,x.POS[q]]!=0)
                assert nz.sum(0).min()==parent.new_min and nz.any(1).sum()==parent.new_days
                assert nz.any(0).sum()==parent.new_names and (y>0).sum(0).min()==parent.personal
                assert all(meta[a]==parent[a] for a in ('days','names','n'))
                general=bool(parent.strict and geo[signal])
                individual=True
                fields={}
                for side,archive in (('old',old),('new',current)):
                    info,ready,enough=r.signs(archive,signal)
                    fields.update({side+'_'+k:t for k,t in info.items()})
                    general&=ready
                    individual&=enough
                out['support'].append(dict(**key,**meta,**fields,active=int(general),
                                            strict=int(general and individual),sha256=code))
            if str(b)!=str(yr):
                arch.append(r.sample(s,y,v,z,xp,parts,prev.trainmask(names,y,v)))
        print(tag,b,flush=True)


def run(check):
    guard(774,check,775)
    r.mp.dps=72
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue775.py'],check=True)
    ref=inputs()
    out=dict(geometry=[],counts=[],support=[])
    prior=None
    for tag,yr in cache621.ENDS.items():
        frame=source(f'{yr}-12-31')
        matrix=cache774.load(tag)
        if prior is not None:
            np.testing.assert_array_equal(matrix[frame.date.dt.year<=2016],prior)
        prior=matrix
        branch(tag,yr,frame,matrix,ref,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[162,1836,162,18]
    for k in ('geometry','counts','support'):
        same=result[k].loc[lambda a:a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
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
