"""K779. Direct and disaggregated means, with temporal guard and signed replays."""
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
from . import pair591 as p,cache621,cache774,queue776 as r,queue775 as diag
from . import queue746 as prev,screen775 as before,screen769

DIR=ROOT/'early_776'


def controls():
    path=before.DIR
    for name,d in [('geometry','8875a0714ebf9fd7c96790fe5bb088dd4341a6f594603e12ff26f588ae558650'),
                   ('counts','a132e0afa2b640d0b8ae14dc7f6307fd8e819a200a0dac7fe670a8b028118743'),
                   ('support','0836f208fc3a3e055e05a5c3c0964e5c244e540f4d120bca3e0fb64908d4b129'),
                   ('gate','d0bec0f70666052bdcd3413842c2244d97e486fdd403d1402bb813cba6196737')]:
        assert sha256((path/(name+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all() and (g.fpassed==(g.signal=='b')).all()
    return pd.read_csv(path/'support.csv')


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+r.LABELS
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    for k,b in stakes.items():
        direct=k+'_D'
        scale='IM' if k=='I' else 'M'
        e=r.effects(y,v,new[direct],b)
        assert abs(e['gain']-loss[direct]+loss[k+'_F'])<1.e-11
        out['effects'].append(dict(**key,signal=k,**e,calibration=loss['XP']-loss[scale],
                                   isolated=loss[scale]-loss[direct]))


def branch(tag,yr,ref,parent,out,buffer,release):
    frame=source(f'{yr}-12-31')
    rows=cache774.load(tag)
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    archive={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        block=ref[(ref.branch==tag)&(ref.block==str(b))]
        z,code=before.queries(panel,s,rows,block)
        for h,old in archive.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            xp=base['XP']
            prev.support(old,start)
            state=r.prepare(old,start)
            out['support'].append(dict(**key,**state[0]))
            prior=parent[(parent.branch==tag)&(parent.block==str(b))&(parent.h==h)]
            assert len(prior)==3 and prior.sha256.eq(code).all()
            assert all(prior[a].eq(state[0][a]).all() for a in ('days','names','n'))
            assert state[0]['active']==int(prior.active.eq(1).all() and prior[prior.signal=='b'].strict.item())
            if release:
                issued=r.apply(names,state,z,xp)
            y,v,parts=diag.targets(panel,s,names,h,rows)
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                old.append(r.sample(s,y,v,z,xp,parts,prev.trainmask(names,y,v)))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k in r.KEYS:
            rule=k+'_F'
            controls=['XP','IM' if k=='I' else 'M']+[k+'_'+a for a in ['D','Q','P','N0']]
            if k=='I':
                controls.append('B_F')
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
    guard(774,check,776)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue774.py','tests/gl3v_gibrid/test_queue775.py','tests/gl3v_gibrid/test_queue776.py'],check=True)
    ref=before.inputs()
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
        assert len(result['ledger'])==1458 and len(result['effects'])==216 and len(result['params'])==1080 and result['gate'].passed.eq(1).all()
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
