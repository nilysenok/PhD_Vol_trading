"""K791. Residual shape information under fixed coverage and controls."""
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
from . import queue787 as phase
from . import pair591 as p,cache621,queue788 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_788'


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
        parent='XP' if k=='K' else 'K'
        e=r.effects(y,v,forecasts[parent],b)
        assert abs(e['gain']-loss[parent]+loss[k])<1.e-11
        changed=int(((abs(b)>1.e-12)&(y>0)).sum())
        out['effects'].append(dict(**key,rule=k,changed=changed,**e))


def primary(tag,yr):
    ref=ROOT/'early_787'
    for k,expected in [('files','8e8ad7ac9fcff60913217bb763e265594b0b357d5a9f9cad48f26af617270db7'),
                       ('support','40e2fdb6102f87ec64a83a1f7c320f8b699124efd77a7aeca0cdba9d32c04966'),
                       ('gate','955fe1dbd76d83d31d71a999dda3de77eb5b1b17dda24e0b2ee61ce73047b130')]:
        assert sha256((ref/(k+'.csv')).read_bytes()).hexdigest()==expected
    g=pd.read_csv(ref/'gate.csv')
    assert len(g)==18 and g.fpassed.eq(1).all()
    frame,inputs=read(f'{yr}-12-31')
    rows=phase.records(frame,inputs)
    assert sha(rows)==pd.read_csv(ref/'files.csv').set_index('branch').loc[tag,'sha256']
    support=pd.read_csv(ref/'support.csv',dtype={'block':str})
    return frame,rows,support[support.branch==tag]


def branch(tag,yr,out,buffer,release):
    frame,z,ref=primary(tag,yr)
    bases,_=cache621.load(tag)
    names=sorted(frame.ticker.unique())
    y0=frame.pivot(index='date',columns='ticker',values='rv')[names]
    dates=y0.index.to_numpy('datetime64[D]')
    rv=y0.to_numpy(float)
    inputs=np.zeros((len(dates),17,27),dtype='<i8')
    for j,name in enumerate(names):
        rows=frame[frame.ticker==name]
        inputs[dates.searchsorted(rows.date.to_numpy('datetime64[D]')),j]=z[rows.index]
    history={h:[] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[(dates>=start)&(dates<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        previous=phase.query(panel,z,s)
        code=sha(previous)
        refs=ref[ref.block==str(b)]
        assert len(refs)==9 and refs.sha256.eq(code).all()
        level=bases[tag,1,str(b)]['B']
        np.testing.assert_array_equal(level,p.query(panel,s,names)['B'])
        data=r.feature(dates,inputs,rv,s,level)
        for pos in [0,len(s)-1]:
            j=dates.searchsorted(s[pos])
            right=r.feature(dates[:j],inputs[:j],rv[:j],s[[pos]],level[[pos]])
            np.testing.assert_array_equal(data[[pos]],right)
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            info,state,varied=r.prepare(old,start,data)
            if release:
                issued=r.apply(state,data,xp,names)
            y,v=p.labels(panel,s,names,h)
            mask=trainer.trainmask(names,y,v)&(data[...,0]>0)
            ready=int(((y>0)&(data[...,0]>0)).any(axis=0).sum())
            out['support'].append(dict(**key,**info,ready=ready,varied=varied,
                active=int(state is not None and varied==21 and ready==17),sha256=code))
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                d,i=np.where(mask)
                assert ((v[mask]>s[d])&(v[mask]<=end)).all()
                old.append((s[d],v[mask],i,data[mask][:,1:],y[mask]/xp[mask]))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k,kind in [(k,i) for k in r.KEYS for i in 'ODM']:
            rule=k+'_'+kind
            controls=['XP','K',k+'_R']+[k+'_'+v for v in dict(O='G',D='OTAM',M='HA')[kind]]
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
    guard(786,check,788)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue787.py','tests/gl3v_gibrid/test_queue788.py'],check=True)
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
        assert len(result['ledger'])==1620 and len(result['effects'])==1350 and len(result['params'])==1134 and result['gate'].passed.eq(1).all()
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
