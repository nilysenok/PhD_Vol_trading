"""K776. Score the three replica actions against direct and level controls."""
from hashlib import sha256
import io
import os
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen614 import evaluate
from .screen686 import blocks,pack
from .screen768 import sha
from . import pair591 as p,cache621,queue771 as features,queue773 as r,queue772 as response
from . import queue746 as prev,screen772 as before,screen769

DIR=ROOT/'early_773'


def controls():
    path=before.DIR
    for name,d in [('support','b4253b19722e0b3dbb054e96c8a814d9cab1da5a950cccc37cd0dd0d1e748b16'),
                   ('gate','6bc3b98465c38669339bec477bc72c6935c5df0edf621fa988353c4a0dbd46ba'),
                   ('moments','c378e325f1c9bf681fcbb253e273ab22bebc1030349b0b5448fde835e98b6bdd'),
                   ('compare','43c20d061a5665a3db4bfdaa3a14c991927c11ca20b63bb519b3d7a733861f0a')]:
        assert sha256((path/(name+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all()
    return pd.read_csv(path/'support.csv')


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+('F0',)+r.LABELS
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    for k,b in stakes.items():
        e=r.effects(y,v,new['F0'],b)
        assert abs(e['gain']-loss['F0']+loss[k+'_F'])<1.e-11
        out['effects'].append(dict(**key,signal=k,**e,calibration=loss['XP']-loss['F0'],
                                   isolated=loss['XP']-loss[k+'_X']))


def branch(tag,yr,ref,parent,out,buffer,release):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    archive={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        z=features.query(panel,s,names)
        block=ref[(ref.branch==tag)&(ref.block==str(b))]
        assert len(block)==102 and block.sha256.eq(sha(z)).all()
        for t in (0,-1):
            short=panel[panel.date<pd.Timestamp(s[t])]
            assert np.array_equal(features.query(short,s[[t]],names),z[[t]])
        for h,old in archive.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            xp=base['XP']
            prev.support(old,start)
            state=r.prepare(old,start)
            out['support'].append(dict(**key,**state[0]))
            prior=parent[(parent.branch==tag)&(parent.block==str(b))&(parent.h==h)]
            assert len(prior)==3 and prior.active.eq(state[0]['active']).all()
            if release:
                issued=r.apply(names,state,z,xp)
            y,v=p.labels(panel,s,names,h)
            for i,name in enumerate(names):
                d=panel[panel.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                old.append(response.sample(names,s,y,v,z,xp,end+np.timedelta64(1,'D'),True))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k in 'SDL':
            rule=k+'_F'
            controls=['XP','F0',k+'_X',k+'_M','C_F']+(['S_F'] if k=='L' else [])
            def advantage(x):
                return x[rule]+1.e-12<x[controls].min(axis=1)
            names=int(advantage(groups).sum())
            win=table.set_index('block').active.astype(bool)
            win &= advantage(a[mask].pivot(index='block',columns='rule',values='loss'))
            for field in ('mae','rmse'):
                z=a[mask].pivot(index='block',columns='rule',values=field)
                win &= z[rule]<=z.XP
            q=win.index.str.contains('Q')
            wins=win[q].sum()
            outer=int(win[~q].item())
            yield dict(branch=tag,h=h,signal=k,wins=wins,outer=outer,names=names,
                       passed=int(wins*4>=q.sum()*3 and outer and names>=9))


def run(check,release):
    guard(771,check,773)
    response.mp.dps=65
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue771.py','tests/gl3v_gibrid/test_queue772.py','tests/gl3v_gibrid/test_queue773.py'],check=True)
    ref,_=before.inputs()
    parent=controls()
    if not release:
        before.run(True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','params','ledger','groups')}
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,parent,out,buf,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==54
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(screen769.gates(a))
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==972 and len(result['effects'])==216 and len(result['params'])==3672 and result['gate'].passed.eq(1).all()
        result['decision']=pd.DataFrame(decision(a,result))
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
