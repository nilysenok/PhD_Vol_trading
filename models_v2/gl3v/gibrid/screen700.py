"""K703. No estimates of forecast losses."""
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue687 as prev, queue700 as g, cache621
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen696 import year_slice

DIR=ROOT/'early_700'


def build(release,reference=True):
    out={k:[] for k in ['coverage','profile','quarter','annual']}
    annual=[]
    for tag,end in cache621.ENDS.items():
        data,_=cache621.load(tag)
        panel=source(f'{end}-12-31')
        if not release:
            panel=panel[['ticker','date']]
        n=0
        total=np.zeros((17,3))
        count={k:np.zeros((17,3),dtype=int) for k in 'SVA'}
        previous=None
        for yr in range(2015,end+1):
            if previous is not None and previous>=np.datetime64(f'{yr}-01-01'):
                raise ValueError('immature')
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
                signals=g.events(xp,t)
                ratios=y/xp[take]
                centers={k:g.centers(n,total,count[k]) for k in 'SVA'}
            previous=v.max()
            for j,h in enumerate(g.H):
                ok={k:np.ones(18,dtype=bool) for k in 'SVA'}
                for i in range(4):
                    use=ix==i
                    key=dict(branch=tag,quarter=f'{yr}Q{i+1}',h=h)
                    out['coverage'].append(dict(**key,n=use.sum(),last=str(s[use][-1]),vmax=str(v[use,0,j].max())))
                    if not release:
                        continue
                    for k,C in signals.items():
                        a,b=centers[k]
                        vals,stats,positive=g.cohort(ratios[use,:,j],C[take][use,:,j],a[:,j],b[:,j])
                        ok[k]&=positive
                        out['quarter'].append(dict(**key,channel=k,**stats))
                        for m,name in enumerate([*names,'ALL']):
                            out['profile'].append(dict(**key,channel=k,ticker=name,n=n,
                                **{field:value[m] for field,value in vals.items()}))
                if release:
                    for k,vote in ok.items():
                        num=vote[:-1].sum()
                        out['annual'].append(dict(branch=tag,year=yr,h=h,channel=k,
                                                  common=vote[-1],personal=num,enough=num>=9))
            if release:
                total+=ratios.sum(0)
                n+=len(ratios)
                for k,C in signals.items():
                    count[k]+=C[take].sum(0)
    result={k:pd.DataFrame(rows) for k,rows in out.items() if rows}
    if reference:
        for name,rows,path in [('coverage',result['coverage'],'early_697'),('coverage',pd.DataFrame(annual),'early_696')]:
            if rows.to_csv(index=False).encode()!=(ROOT/path/(name+'.csv')).read_bytes():
                raise ValueError(path)
    for k,nrow in zip(out,(72,3888,216,54)):
        if not release and k!='coverage':
            continue
        a=result[k]
        if len(a)!=nrow:
            raise ValueError(k)
        col='year' if k=='annual' else 'quarter'
        first=a[a[col].astype(str).str.startswith('2015')].drop(columns='branch')
        if not first.duplicated(keep=False).all():
            raise ValueError('repeated year')
    return result


def run(check,release):
    guard(699,check,700)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue700.py'],check=True)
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
        if k=='annual':
            print(a.to_string(index=False))


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
