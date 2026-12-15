"""K700. No estimates of forecast losses."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue687 as prev, queue697 as g, cache621
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen696 import year_slice

DIR=ROOT/'early_697'


def build(release,reference=True):
    out={k:[] for k in ['coverage','personal','quarter','intervals','summary']}
    annual=[]
    for tag,end in cache621.ENDS.items():
        data,_=cache621.load(tag)
        panel=source(f'{end}-12-31')
        if not release:
            panel=panel[['ticker','date']]
        prior={h:[] for h in g.H}
        for yr in range(2015,end+1):
            names,info,take,v,y=year_slice(panel,yr,release)
            annual.append(dict(branch=tag,year=yr,**info))
            s=np.unique(panel.loc[panel.date.dt.year==yr,'date'].to_numpy('datetime64[D]'))[take]
            ix=g.quarters(s,v)
            periods=[str(b) for b in blocks(end) if b.start_time.year==yr]
            if len(periods)!=(1 if yr==end else 4):
                raise ValueError('vintage')
            xp,t=(np.concatenate([np.stack([data[tag,h,b][k] for h in g.H],2)
                                  for b in periods]) for k in ['XP','T'])
            if len(xp)!=len(take):
                raise ValueError('origins')
            if release:
                z=prev.features(xp,t)[take,:,:,2]
                r=y/xp[take]
            for j,h in enumerate(g.H):
                for i in range(4):
                    use=ix==i
                    key=dict(branch=tag,quarter=f'{yr}Q{i+1}',h=h)
                    out['coverage'].append(dict(**key,n=use.sum(),last=str(s[use][-1]),vmax=str(v[use,0,j].max())))
                    if not release:
                        continue
                    a,m,mu,shift,bound=g.cohort(r[use,:,j],z[use,:,j])
                    prior[h].append(a)
                    out['quarter'].append(dict(**key,mu=mu,**dict(zip(g.KEYS,a[-1])),shift=shift,bound=bound))
                    for name,u,vec in zip(names,m,a[:-1]):
                        out['personal'].append(dict(**key,ticker=name,m=u,**dict(zip(g.KEYS,vec))))
                if not release:
                    continue
                q=np.stack(prior[h])
                for part,x in [('Y',q[-4:]),('P',q)]:
                    key=dict(branch=tag,year=yr,h=h,part=part)
                    fields,stats=g.intervals(x)
                    out['summary'].append(dict(**key,**stats))
                    for k,name in enumerate([*names,'ALL']):
                        out['intervals'].append(dict(**key,ticker=name,**{u:b[k] for u,b in fields.items()}))
    if reference and pd.DataFrame(annual).to_csv(index=False).encode()!=(ROOT/'early_696/coverage.csv').read_bytes():
        raise ValueError('K699')
    result={}
    for (name,rows),n in zip(out.items(),(72,1224,72,648,36)):
        if not release and name!='coverage':
            continue
        if len(rows)!=n:
            raise ValueError(name)
        a=pd.DataFrame(rows)
        if name=='summary':
            for _,b in a[a.part=='P'].groupby(['branch','h']):
                if (b[list(g.KEYS)].diff()>0).any().any():
                    raise ValueError('monotonicity')
        result[name]=a
    return result


def run(check,release):
    guard(696,check,697)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue697.py'],check=True)
    DIR.mkdir(exist_ok=True)
    for k,a in build(release).items():
        packet=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check or release and k=='coverage':
            np.testing.assert_equal(path.read_bytes(),packet)
        else:
            with path.open('xb') as f:
                f.write(packet)
        print(k,len(a))
        if k=='summary':
            print(a.to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
