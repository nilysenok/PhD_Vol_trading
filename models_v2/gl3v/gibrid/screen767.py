"""K770. Separate support from forecast loss and probability scoring."""
from hashlib import sha256
from decimal import getcontext
import io
import os
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen614 import evaluate
from .screen686 import blocks,pack
from . import pair591 as p,cache621,cache765,queue767 as r,queue766 as data
from . import queue746 as prev,screen766 as before

DIR=ROOT/'early_767'


def controls():
    path=before.DIR
    for name,d in [('support','fb2e2d63080f3b8be1898c86bb38af19a8abe1154beac1d5527004b4d1ed8aa7'),
                   ('gate','eed4e75c5387189f1ded81d069eaea2d6ab26186c98173b223977029fdac4e97')]:
        assert sha256((path/(name+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all()
    return pd.read_csv(path/'support.csv')


def merge(base,issued):
    names=cache621.PARENTS+tuple(k+'_'+letter for k in 'LSW' for letter in ('F0','T','V','O'))
    keys=list(base)+[key for part in issued for key in part]
    if len(set(keys))!=17 or tuple(keys)!=names:
        raise ValueError('forecast labels')
    result=base.copy()
    for part in issued:
        result.update(part)
    return result


def score(key,out,issued,buffer,names,s,y,v,j,panel,base,year):
    forecasts=merge(base,[item[0][0] for item in issued.values()])
    assert all(np.isfinite(x).all() and (x>0).all() for x in forecasts.values())
    hashes={k:pack(buffer[0],x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    for k,((_,prob,params,side),center) in issued.items():
        out['params'].append(dict(**key,signal=k,**params))
        effects=r.effects(y,j,v,base['XP'],side,center)
        name=k.upper()+'_'
        assert abs(effects['gain']-loss[name+'F0']+loss[name+'V'])<1.e-11
        out['effects'].append(dict(**key,signal=k,**effects))
        for letter,z in prob.items():
            code=pack(buffer[1],z)
            out['prob'].append(dict(**key,rule=letter,**r.brier(y,j,z),days=len(s),sha256=code))


def branch(tag,yr,ref,parent,out,buffer,release):
    frame=source(f'{yr}-12-31')
    rows=cache765.load(tag)
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    archive={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        z,code=before.queries(frame,s,rows,ref[(ref.branch==tag)&(ref.block==str(b))])
        for h,old in archive.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            xp=base['XP']
            meta=prev.support(old,start)
            training=tuple(map(np.concatenate,zip(*old))) if old else None
            issued={}
            for k in r.KEYS:
                rec=parent.loc[(tag,str(b),h,k)]
                assert rec.sha256==code and meta['n']==rec.n
                info,model=r.fit(training,k,release)
                for col in ('days','names','zero','positive','ordinary'):
                    assert info[col]==rec['old_'+col]
                out['support'].append(dict(**key,signal=k,**info,active=int(info['ready'] and rec.active)))
                if release:
                    issued[k]=(r.apply(z,k,xp,model),model[3])
            y,v,j=data.targets(panel,s,names,h)
            if release:
                score(key,out,issued,buffer,names,s,y,v,j,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                mask=prev.trainmask(names,y,v)
                old.append(data.sample(s,y,v,j,z,mask)+(xp[mask],))
        print(tag,b,flush=True)


def decisions(key,table,a,g,b):
    tag,h,k=key
    signal=k.upper()+'_'
    use=(a.branch==tag)&(a.h==h)
    p=a[use]
    sel=(g.branch==tag)&(g.h==h)&(g.axis=='ticker')
    groups=g[sel].pivot(index='key',columns='rule',values='dq')
    def advantage(t):
        controls=['XP']+[signal+j for j in ('F0','T','O')]
        return t[signal+'V']+1e-12<t[controls].min(axis=1)
    names=int(advantage(groups).sum())
    win=table.set_index('block').active.astype(bool)
    win &= advantage(p.pivot(index='block',columns='rule',values='loss'))
    for field in ('mae','rmse'):
        z=p.pivot(index='block',columns='rule',values=field)
        win &= z[signal+'V']<=z.XP
    if k=='l':
        z=b[(b.branch==tag)&(b.h==h)].pivot(index='block',columns='rule',values='brier')
        win &= z.B1+1e-12<z.B0
    return win,names


def decide(support,result=None):
    for key,table in support.groupby(['branch','h','signal']):
        tag,h,k=key
        if result is None:
            win=table.set_index('block').active.astype(bool)
        else:
            win,n=decisions(key,table,result['ledger'],result['groups'],result['prob'])
        q=win.index.str.contains('Q')
        wins=win[q].sum()
        outer=int(win[~q].item())
        passed=bool(wins*4>=q.sum()*3 and outer)
        row=dict(branch=tag,h=h,signal=k,wins=wins,outer=outer)
        if result is not None:
            row.update(names=n)
            passed=passed and n>=9
        yield dict(**row,passed=int(passed))


def run(check,release):
    guard(765,check,767)
    getcontext().prec=80
    r.mp.dps=88
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue767.py'],check=True)
    ref=before.inputs()
    parent=controls().set_index(['branch','block','h','signal'],verify_integrity=True).sort_index()
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=18 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','params','effects','ledger','groups','prob')}
    buf=io.BytesIO(),io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,parent,out,buf,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==162
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(decide(a))
    files={}
    stream=b''.join(z.getvalue() for z in buf)
    if release:
        assert len(result['ledger'])==918 and len(result['prob'])==108 and result['gate'].passed.eq(1).all()
        result['decision']=pd.DataFrame(decide(a,result))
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
