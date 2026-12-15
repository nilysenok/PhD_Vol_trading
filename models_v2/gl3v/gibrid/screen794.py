"""K797. Shrinkage and refusal with an independent donor-only prior."""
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
from .screen762 import read
from .screen774 import sha
from . import queue789 as phase
from . import pair591 as p,cache621,queue794 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_794'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+r.LABELS
    assert len(forecasts)==13 and len(new)==8
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    out['usage'].append(dict(**key,accepted=sum(a['alpha']>0 for a in params if a['rule']=='R')))
    for k,b in stakes.items():
        e=r.effects(y,v,forecasts['XP'],b)
        assert abs(e['gain']-loss['XP']+loss[k])<1.e-11
        changed=int(((abs(b)>1.e-12)&(y>0)).sum())
        out['effects'].append(dict(**key,rule=k,changed=changed,**e))
        if k in r.ORDER:
            ref='L' if k=='R' else 'N'
            effect=r.split(y,forecasts['XP'],b,stakes[ref])
            assert abs(sum(effect.values())-loss[ref]+loss[k])<1.e-11
            out['activity'].append(dict(**key,rule=k,**effect))


def primary(tag,yr):
    ref=ROOT/'early_789'
    for k,expected in [('files','61bbe59acaab75b59db78834518abd0d4fd29424ca5bc430d3cfdb3e2d2730a5'),
                       ('detail','c658afcaac9b99597afb8e6c6fcb8af40f17cf606c036e4cabbb744af27516e1')]:
        assert sha256((ref/(k+'.csv')).read_bytes()).hexdigest()==expected
    path=ROOT/'early_790/gate.csv'
    assert sha256(path.read_bytes()).hexdigest()=='d4f8ae4b15aff3d41a1659f01231a88ce5a269783b6f0c4c2750ea0f5ceaec5b'
    a=pd.read_csv(path)
    g=a[a.channel=='E']
    assert len(g)==6 and g.outer.eq(1).all() and (g.quarters>=np.where(g.branch=='full',3,9)).all()
    frame,inputs=read(f'{yr}-12-31')
    rows=phase.records(frame,inputs)
    assert sha(rows)==pd.read_csv(ref/'files.csv').set_index('branch').loc[tag,'sha256']
    old=pd.read_csv(ref/'detail.csv',dtype={'block':str})
    return frame,rows,old[old.branch==tag].set_index(['block','ticker','rule'])


def branch(tag,yr,out,buffer,release):
    frame,z,ref=primary(tag,yr)
    bases,_=cache621.load(tag)
    names=sorted(frame.ticker.unique())
    dates=np.unique(frame.date.to_numpy('datetime64[D]'))
    history={h:[] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[(dates>=start)&(dates<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        weights=[]
        data=np.zeros((len(s),17,4),dtype='<i8')
        src=np.zeros((len(s),17,23),dtype='datetime64[D]')
        for j,(name,g) in enumerate(frame.groupby('ticker',sort=True)):
            d=g.date.to_numpy('datetime64[D]')
            x=z[g.index]
            data[:,j],src[:,j]=r.query(d,x,s)
            for pos in [0,len(s)-1]:
                prefix=d<s[pos]
                a,v=r.query(d[prefix],x[prefix],s[[pos]])
                np.testing.assert_array_equal(a[0],data[pos,j])
                np.testing.assert_array_equal(v[0],src[pos,j])
            train=x[(d<start)&(x[:,0]>0),1:].tolist()
            w,_,ok=phase.fit(train)
            assert ok
            weights.append({k:float(v) for k,v in w.items()})
            for k,t in w.items():
                assert abs(float(t)-ref.loc[(str(b),name,k),'weight'])<1.e-14
        code=sha(data)
        level=bases[tag,1,str(b)]['B']
        np.testing.assert_array_equal(level,p.query(panel,s,names)['B'])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            info,varied,state=r.eligible(old,start)
            if release:
                issued=r.apply(state,data,xp,names)
            y,v=p.labels(panel,s,names,h)
            mask=trainer.trainmask(names,y,v)&(data[...,0]>0)
            ready=int(((y>0)&(data[...,0]>0)).any(axis=0).sum())
            out['support'].append(dict(**key,**info,ready=ready,varied=varied,
                active=int(state is not None and varied==2 and ready==17),sha256=code))
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                d,i=np.where(mask)
                assert ((v[mask]>s[d])&(v[mask]<=end)).all()
                old.append((s[d],v[mask],i,r.transform(data[mask]),src[mask],y[mask]/xp[mask]))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            controls=['XP','U','N','S']+dict(L=['O'],F=['P_F'],R=['L','O'])[rule]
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
            yield dict(branch=tag,h=h,rule=rule,wins=wins,outer=outer,names=names,
                       passed=int(wins*4>=q.sum()*3 and outer and names>=9))


def run(check,release):
    guard(792,check,794)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue791.py','tests/gl3v_gibrid/test_queue794.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','usage','activity','params','ledger','groups')}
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
    for k in ('gate','support'):
        assert result[k].to_csv(index=False).encode()==(ROOT/'early_791'/(k+'.csv')).read_bytes()
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==702 and len(result['effects'])==432 and len(result['params'])==7344 and result['gate'].passed.eq(1).all()
        old=ROOT/'early_791/ledger.csv'
        assert sha256(old.read_bytes()).hexdigest()=='8a45304ebe80778befeb112c44903050fa55036bbf62b54f62f51f4ec42e08a8'
        def signature(table):
            u=table[table.rule=='U']
            assert len(u)==54
            return u.set_index(['branch','block','h']).sha256.to_dict()
        assert signature(result['ledger'])==signature(pd.read_csv(old,dtype={'block':str}))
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
