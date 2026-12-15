"""K684. Auxiliary risk distribution only, no hybrid price release."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from . import queue681 as g
from .screen591 import ROOT,guard,source

DIR=ROOT/'early_681'


def diagnostics(tag,year,frame,records,stream,bank):
    axis,names,q,has=g.matrix(frame)
    if axis[-1]>np.datetime64(f'{year}-12-31'):
        raise ValueError('end')
    for block,h,ix,y,rows,m,v in g.specimens(axis,names,q,has,year):
        key=dict(branch=tag,block=block,h=h)
        for r in rows:
            records['support'].append(dict(**key,**r))
        if h==1:
            for j in ix:
                records['dates'].append(dict(branch=tag,block=block,s=str(axis[j]),d=str(axis[j-1])))
        for k,signal in enumerate(g.CHANNELS):
            packet=np.ascontiguousarray(y[k],dtype='<f8').tobytes()
            stream.extend(packet)
            item=dict(**key,signal=signal)
            records['ledger'].append(dict(**item,days=len(ix),sha256=sha256(packet).hexdigest()))
            bank.append((item,names,axis,y[k],m,v))


def eligible(support):
    x=pd.DataFrame(support)
    d=x.groupby(['branch','signal','h','block']).active.agg(['min','size'])
    if len(d)!=162 or not d['size'].eq(17).all():
        raise ValueError('incomplete')
    for (branch,_,_),v in d.groupby(level=[0,1,2]):
        end,n=('2016',4) if branch=='full' else ('2018',12)
        last=v.index.get_level_values('block')==end
        if sum(last)!=1 or len(v)!=n+1 or not v.loc[last,'min'].item() or 4*v.loc[~last,'min'].sum()<3*n:
            return False
    return True


def score(key,names,axis,pred,m,v):
    # First average over recipients with the same realised target date.
    use=np.isfinite(m)
    i,j=np.nonzero(use)
    ix=v[use]
    if not len(ix) or (ix<0).any():
        raise ValueError('labels')
    goal=m[use]
    z=np.maximum(goal-1.,0.)
    f=pred[use]
    losses=(f-np.column_stack((goal,z,z,z,z,goal)))**2
    t,F=f[:,1],f[:,2]
    frame=pd.DataFrame(losses,columns=g.COLS)
    frame['linear']=2.*(z-F)*(t-F)
    frame['cost']=(t-F)**2
    frame['gain']=frame.F-frame.tau
    frame['level']=frame.m0-frame.mu
    np.testing.assert_allclose(frame.gain,frame.linear-frame.cost,rtol=1.e-9,atol=1.e-9)
    frame['v']=axis[ix]
    frame['name']=np.asarray(names)[j]
    dates=frame.drop(columns='name').groupby('v').mean()
    individual=frame.groupby(['name','v']).mean().groupby('name').mean()
    months=dates.groupby(dates.index.to_period('M')).mean()
    rows=[]
    for group,df in (('date',dates),('month',months),('ticker',individual)):
        for name,r in df.iterrows():
            label=str(name.date()) if group=='date' else str(name)
            rows.append(dict(**key,axis=group,id=label,**r.to_dict()))
    r=dates.mean()
    passed=bool(min(r.F,r.P,r.U)-r.tau>1.e-10 and r.level>1.e-10)
    return dict(**key,n=len(ix),missing=m.size-len(ix),days=len(dates),
                winners=int((individual.gain>1.e-10).sum()),months=int((months.gain>0.).sum()),
                peak=dates.gain.max()/len(dates),win=int(passed),**r.to_dict()),rows


def decision(records):
    rows=[]
    df=pd.DataFrame(records)
    for (tag,h,k),group in df.groupby(['branch','h','signal']):
        inside=group.block.str.contains('Q')
        last=group[~inside].iloc[0]
        wins=group.loc[inside,'win'].sum()
        yes=bool(wins*4>=3*inside.sum() and last.win and last.winners>=9)
        rows.append(dict(branch=tag,h=h,signal=k,wins=wins,outer=last.win,names=last.winners,passed=yes))
    return rows


def write(records,check):
    for k,data in records.items():
        dest=DIR/(k+'.csv')
        content=pd.DataFrame(data).to_csv(index=False).encode()
        if check:
            if dest.read_bytes()!=content:
                raise ValueError(k)
        else:
            with dest.open('xb') as f:
                f.write(content)


def run(check,export,release):
    if export and (not check or release):
        raise ValueError('check required')
    guard(681,check,681)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue681.py'],check=True)
    records=dict(support=[],dates=[],ledger=[])
    stream=bytearray()
    bank=[]
    for tag,year in [('full',2016),('T2019',2018)]:
        diagnostics(tag,year,source(f'{year}-12-31'),records,stream,bank)
    ok=eligible(records['support'])
    if len(stream)!=sum(r['days'] for r in records['ledger'])*17*6*8:
        raise ValueError('shape')
    DIR.mkdir(exist_ok=True)
    write(records,check or release)
    print('support',ok,'SHA',sha256(stream).hexdigest())
    if export:
        return stream
    if release or (check and (DIR/'errors.csv').exists()):
        if not ok:
            raise ValueError('insufficient support')
        table=dict(errors=[],groups=[])
        for entry in bank:
            row,group=score(*entry)
            table['errors'].append(row)
            table['groups'].extend(group)
        table['decision']=decision(table['errors'])
        write(table,check)
        print(pd.DataFrame(table['decision']))


if __name__=='__main__':
    import os
    emit='--stream' in sys.argv
    if emit:
        with os.fdopen(os.dup(1),'wb') as stdout:
            os.dup2(2,1)
            stdout.write(run('--check' in sys.argv,True,False))
    else:
        run('--check' in sys.argv,False,'--release' in sys.argv)
