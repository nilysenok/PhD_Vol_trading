"""K730. Auditable early diagnostics of conditional dispersion."""
import sys
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from . import pair591 as p, cache621, queue727 as g

DIR=ROOT/'early_727'
H=(1,5,22)


def personal(panel,days,h,old,names):
    rows=[]
    for i,name in enumerate(names):
        one=panel[panel.ticker==name]
        d=one.date.to_numpy('datetime64[D]')
        y=one.rv.to_numpy(float)
        idx=days.searchsorted(d[:-h])
        if not np.array_equal(days[idx],d[:-h]):
            raise ValueError('origin')
        for u,v,actual in zip(idx,d[h:],y[h:]):
            if v<=days[u] or actual<=0 or not np.isfinite(actual) or old[u,i]<=0:
                raise ValueError('outcome')
            rows.append((i,u,v,actual/old[u,i]))
    return rows


def branch(tag,yr,anchor,parts,out):
    data,_=cache621.load(tag)
    panel=source(f'{yr}-12-31')
    days=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    observations=[]
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=days[(days>=start)&(days<=end)]
        sub=panel[panel.date.between(pd.Timestamp(start),pd.Timestamp(end))]
        limit=s[len(s)//2]
        prefix=sub[sub.date<=pd.Timestamp(limit)]
        side=p.query(panel[panel.date<=pd.Timestamp(end)],s,names)['t']
        np.testing.assert_array_equal(p.query(panel[panel.date<pd.Timestamp(limit)],
            s[s<=limit],names)['t'],side[s<=limit])
        for j,h in enumerate(H):
            value=data[tag,h,str(b)]['XP']
            rows=personal(sub,s,h,value,names)
            k=(s<=limit)
            assert personal(prefix,s[k],h,value[k],names)==[r for r in rows if r[2]<=limit]
            for i,name in enumerate(names):
                seq=[r for r in rows if r[0]==i]
                key=(tag,str(b),h,name)
                a=anchor.loc[key]
                c=parts.loc[key]
                assert len(seq)==a.n and a.zeros==0
                assert (str(s[seq[0][1]]),str(s[seq[-1][1]]),str(seq[0][2]),str(seq[-1][2]))==tuple(c)
                observations.extend((str(b),h,name,17*j+i,v,side[u,i],r) for _,u,v,r in seq)
    frame=pd.DataFrame(observations,columns='block h ticker channel v t r'.split())
    frame['month']=frame.v.dt.strftime('%Y-%m')
    logs=g.factors(frame.r.to_numpy())
    frame[list(g.LAWS)]=logs
    frame['all']='all'
    for axis in ['all','month','t']:
        keys=['block','h','ticker',axis]
        mat=frame.groupby(keys)[list(g.LAWS)]
        table=mat.sum()
        table['n']=mat.size()
        table=table.reset_index().rename(columns={axis:'key'})
        table['key']=table['key'].astype(str)
        table['branch']=tag
        table['axis']=axis
        out['sums'].append(table.melt(id_vars='branch block h ticker axis key n'.split(),
                                        var_name='law',value_name='log'))
    dates,values,history=g.path(frame.v.to_numpy('datetime64[D]'),frame.channel.to_numpy(),logs,51)
    for j,h in enumerate((*H,0)):
        cols=slice(17*j,17*(j+1)) if h else slice(None)
        totals,stats=g.aggregate(values[:,cols],history[:,cols])
        for i,k in enumerate(g.LAWS):
            out['path'].extend(dict(branch=tag,v=str(v),law=k,h=h,log=x)
                               for v,x in zip(dates,totals[:,i]))
            out['end'].append(dict(branch=tag,law=k,h=h,**{a:b[i] for a,b in stats.items()}))


def run(check):
    guard(726,check,727)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue727.py'],check=True)
    inputs=[]
    for k,target in [('summary','9bb20dd206372f5daa28ef509abad29537b0a21b1019939795875e2fa33a53bf'),
                     ('calendar','1bf15763e0c938e90e71ba07208ca1a783b4dbfb1db80770762de52e9b0d06c8')]:
        path=ROOT/'early_726'/(k+'.csv')
        if sha256(path.read_bytes()).hexdigest()!=target:
            raise ValueError(k)
        inputs.append(pd.read_csv(path,dtype={'block':str}).set_index(['branch','block','h','ticker']))
    out=dict(sums=[],path=[],end=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,*inputs,out)
    result={k:pd.concat(a,ignore_index=True) if k=='sums' else pd.DataFrame(a) for k,a in out.items()}
    last=result['end'].query('h==0')
    flags=[]
    for k in 'ELM':
        r=last[last.law==k]
        assert len(r)==2
        flags.append(dict(law=k,passed=int(r[['log','low']].min().min()>=np.log(300))))
    result['gate']=pd.DataFrame(flags)
    DIR.mkdir(exist_ok=True)
    for name,table in result.items():
        payload=table.to_csv(index=False).encode()
        target=DIR/(name+'.csv')
        if check:
            if target.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with target.open('xb') as f0:
                f0.write(payload)
        print(name,len(table),sha256(payload).hexdigest())
    print(last.to_string(index=False),flags)


if __name__=='__main__':
    run('--check' in sys.argv)
