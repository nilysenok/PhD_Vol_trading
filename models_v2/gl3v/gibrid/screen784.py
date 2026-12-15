"""K787. Blockwise joint shrinkage with a signed K786 feature cache."""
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
from . import pair591 as p,cache621,queue783 as oldrule,queue784 as r,cache783,queue780 as prev
from . import queue746 as trainer,screen769

DIR=ROOT/'early_784'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params,slopes=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+r.LABELS
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    out['slopes'].extend(dict(**key,**a) for a in slopes)
    for k in r.KEYS:
        for kind in 'RSZ':
            item=k+'_'+kind
            level='L0' if kind=='Z' else 'F0'
            parent=level if kind=='Z' else k+'_C'
            a=np.zeros_like(y) if kind=='Z' else stakes[parent]
            e=r.price(y,v,new[level],a,stakes[item])
            assert abs(e['gain']-loss[parent]+loss[item])<1.e-11
            out['effects'].append(dict(**key,signal=k,kind=kind,**e))


def branch(tag,yr,out,buffer,release):
    frame,names,dates,rv,issue=inputs(tag,yr)
    bases,_=cache621.load(tag)
    book0=pd.read_csv(cache783.FILE)
    db=ROOT/'early_783'
    assert sha256((db/'index.csv').read_bytes()).hexdigest()=='95cf760f62ca48379f1abdf8c8134fcf8e50fa7c7e6fa1ab9fa1231e19bed378'
    index=pd.read_csv(db/'index.csv')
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
            current=book0[(book0.branch==tag)&(book0.block==str(b))&(book0.h==h)].iloc[0]
            key1,z=cache783.load(db/'cache',tag,b,h,dates,names,rv,baseline,xp,idx,current)
            assert index[(index.branch==tag)&(index.block==str(b))&(index.h==h)].key.item()==key1
            state=oldrule.prepare(history,start)
            if release:
                t=dates.searchsorted(np.concatenate([w[1] for w in history])) if history else np.array([],int)
                issued=r.apply(names,state,z,xp[idx],t,h)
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
                history.append((dates[u-1],dates[u+h],z[pick,:,1:],codes[u+h,:,1]+oldrule.U))
        print(tag,h,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k,kind in [(u,v) for u in 'UVW' for v in 'RSZ']:
            rule=k+'_'+kind
            controls=['XP','F0',k+'_F',k+'_C',k+'_P']
            if kind=='S':
                controls.extend([k+'_R',k+'_D'])
            if kind=='Z':
                controls.extend(['L0',k+'_S'])
            if k=='W':
                controls.extend(['V_'+kind,'K_'+kind])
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
            yield dict(branch=tag,h=h,signal=k,kind=kind,wins=wins,outer=outer,names=names,
                       passed=int(wins*4>=q.sum()*3 and outer and names>=9))


def run(check,release):
    guard(783,check,784)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue783.py',
        'tests/gl3v_gibrid/test_cache783.py','tests/gl3v_gibrid/test_queue784.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','params','slopes','ledger','groups')}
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
    for k in ('support','gate'):
        assert result[k].to_csv(index=False).encode()==(ROOT/'early_783'/(k+'.csv')).read_bytes()
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==1890 and len(result['effects'])==648 and len(result['params'])==216 and result['gate'].passed.eq(1).all()
        result['decision']=pd.DataFrame(decision(a,result))
        assert len(result['slopes'])==3672 and len(result['decision'])==54
        old=pd.read_csv(ROOT/'early_783'/'ledger.csv')
        keys=['branch','block','h','rule']
        # K786 P and D denote different interventions from K787 P and D.
        retained=cache621.PARENTS+('F0',)+tuple(k+'_F' for k in r.KEYS)
        assert len(set(retained))==10
        comp=old[old.rule.isin(retained)].merge(result['ledger'],on=keys,validate='one_to_one')
        assert comp.groupby('rule').size().to_dict()==dict.fromkeys(retained,54)
        assert len(comp)==540 and comp.sha256_x.eq(comp.sha256_y).all()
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
