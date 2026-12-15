"""K786. Revision forecasts on matured disjoint endpoints."""
from hashlib import sha256
import io
import os
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen614 import evaluate
from .screen686 import blocks,pack
from .screen777 import inputs
from . import pair591 as p,cache621,queue783 as r,queue780 as prev
from . import queue746 as trainer,screen769

DIR=ROOT/'early_783'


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
        e=r.effects(y,v,new['F0'],b)
        assert abs(e['gain']-loss['F0']+loss[k+'_F'])<1.e-11
        out['effects'].append(dict(**key,signal=k,**e,calibration=loss['XP']-loss['F0']))


def branch(tag,yr,out,buffer,release):
    frame,names,dates,rv,issue=inputs(tag,yr)
    bases,_=cache621.load(tag)
    book=ROOT/'early_780'/'clock.csv'
    assert sha256(book.read_bytes()).hexdigest()=='6470c28f03905714284fd20fe97b02917e668b5a568a0f30301c44a38e7ce569'
    ref=pd.read_csv(book)
    for j,h in enumerate((1,5,22),1):
        history=[]
        xp=issue[:,:,j]
        baseline=issue[:,:,0]
        codes=prev.receipts(dates,names,rv,xp,h)
        digest=sha256(codes.tobytes()).hexdigest()
        for b in blocks(yr):
            key=dict(branch=tag,block=str(b),h=h)
            info=ref[(ref.branch==tag)&(ref.block==str(b))&(ref.h==h)].iloc[0]
            assert info.sha256==digest
            start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
            idx=np.flatnonzero((dates>=start)&(dates<=end))
            s=dates[idx]
            panel=frame[frame.date<=pd.Timestamp(end)]
            z=r.signals(dates,names,rv,baseline,xp,idx)
            for w in (0,-1):
                u=idx[w]
                np.testing.assert_array_equal(z[w],r.signals(dates[:u],names,rv[:u],
                    baseline[:u],xp[:u+1],[u])[0])
            state=r.prepare(history,start)
            if release:
                issued=r.apply(names,state,z,xp[idx])
            y,v=p.labels(panel,s,names,h)
            mask=trainer.trainmask(names,y,v)
            ready=int(((y>0)&(z[...,0]==1)).any(axis=0).sum())
            out['support'].append(dict(**key,**state[0],ready=ready,active=int(state[2] and ready==17),
                sha256=sha256(z.tobytes()).hexdigest()))
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,bases[tag,h,str(b)],str(b)==str(yr))
            a,_,_=prev.eligible(codes[:idx[-1]+1],idx,h)
            ok=(mask&(dates.searchsorted(v)==idx[:,None]+h)).all(1)
            np.testing.assert_array_equal(a,idx[ok]+h)
            assert len(a)==info.A
            if str(b)!=str(yr):
                pick=ok&(z[:,0,0]>0)
                u=idx[pick]
                assert (u>0).all() and (dates[u+h]<np.datetime64(b.end_time,'D')+1).all()
                np.testing.assert_array_equal(codes[u+h,:,0],np.broadcast_to(u[:,None]+1,(len(u),17)))
                history.append((dates[u-1],dates[u+h],z[pick,:,1:],codes[u+h,:,1]+r.U))
        print(tag,h,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k in r.KEYS[:3]:
            rule=k+'_F'
            controls=['XP','F0']+[k+'_'+a for a in 'DPN']
            if k=='V':
                controls.append('U_F')
            if k=='W':
                controls.extend(['V_F','K_F'])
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
    guard(783,check,783)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue783.py'],check=True)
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
        branch(tag,yr,out,buf,release)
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
        assert len(result['ledger'])==1188 and len(result['effects'])==216 and len(result['params'])==11016 and result['gate'].passed.eq(1).all()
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
