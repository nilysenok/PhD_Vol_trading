"""K769. Audit availability and rank before evaluating any forecast."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen765 import sha,gates
from . import queue746 as prev,cache621,queue765 as x,queue766 as r,cache765

DIR=ROOT/'early_766'


def inputs():
    path=ROOT/'early_765'
    for k,d in [('files','e607a39e6383517dc351f606e8c27aa942ac76fc1eea1fe89897da2f0ee2a5d1'),
                ('support','e9eb2db22a4796e2440507270f4a21eb5c477779bb47ca21fcadbc63865fd9fe'),
                ('gate','3a4491882e846a6d761f0de266cb3284acf36a7497fcf788ebcf93c4385d0559')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all() and g.loc[g.signal!='s','fpassed'].eq(1).all()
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
            for strong in (0,1):
                obs=r.geometry(z.reshape(-1,32),signal,strong)
                geo[signal]&=obs['rank']==obs['without']+1 and obs['rms']>1.e-6
                out['geometry'].append(dict(branch=tag,block=str(b),signal=signal,strong=strong,**obs))
        for h,arch in history.items():
            meta=prev.support(arch,start)
            y,v,j=r.targets(f,s,names,h)
            assert bases[tag,h,str(b)]['XP'].shape==y.shape
            current=r.sample(s,y,v,j,z,y>0)
            old=tuple(map(np.concatenate,zip(*arch))) if arch else None
            for q,signal in enumerate(x.KEYS):
                key=dict(branch=tag,block=str(b),h=h,signal=signal)
                parent=ref[(ref.h==h)&(ref.signal==signal)].iloc[0]
                nz=(y>0)&(z[...,x.POS[q]]!=0)
                assert nz.sum(0).min()==parent.new_min and nz.any(1).sum()==parent.new_days
                assert nz.any(0).sum()==parent.new_names and (y>0).sum(0).min()==parent.personal
                assert all(meta[a]==parent[a] for a in ('days','names','n'))
                general=bool((parent.active if signal=='s' else parent.strict) and geo[signal])
                individual=signal!='s'
                fields={}
                for side,archive in (('old',old),('new',current)):
                    info,counts,ready,enough=r.profile(archive,signal)
                    fields.update({side+'_'+k:t for k,t in info.items()})
                    general&=ready
                    individual&=enough
                    for name,u in zip(names,counts):
                        out['counts'].append(dict(**key,side=side,ticker=name,n=u[0],
                                                  zero=u[1],positive=u[2],ordinary=u[3]))
                out['support'].append(dict(**key,**meta,**fields,active=int(general),
                                            strict=int(general and individual),sha256=code))
            if str(b)!=str(yr):
                arch.append(r.sample(s,y,v,j,z,prev.trainmask(names,y,v)))
        print(tag,b,flush=True)


def run(check):
    guard(765,check,766)
    card='docs/plany/gibrid/kartochki/K769B_krug766.md'
    assert subprocess.check_output(['git','show','15fcc97d4:'+card],cwd=ROOT.parents[2])==(ROOT.parents[2]/card).read_bytes()
    r.mp.dps=72
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue766.py'],check=True)
    ref=inputs()
    out=dict(geometry=[],counts=[],support=[])
    prior=None
    for tag,yr in cache621.ENDS.items():
        frame=source(f'{yr}-12-31')
        matrix=cache765.load(tag)
        if prior is not None:
            np.testing.assert_array_equal(matrix[frame.date.dt.year<=2016],prior)
        prior=matrix
        branch(tag,yr,frame,matrix,ref,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[108,5508,162,18]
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
