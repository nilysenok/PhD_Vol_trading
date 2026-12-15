"""K773. Inspect matched analogues on development blocks only."""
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
from . import pair591 as p,cache621,cache768,queue770 as r,queue769 as data
from . import queue746 as prev,screen769 as before

DIR=ROOT/'early_770'


def controls():
    path=before.DIR
    for name,d in [('support','31d5f5ef44a05992cc3a028e42beab58ef411f010696f7aa72a4f77f3ba21bc4'),
                   ('gate','7e24ff2bb77611d7f5422574cce9eee92d40b51c7ad7ccb05aab9c6d424da6e5'),
                   ('personal','bd9c328443e147991074851c9b195506024250c05526cc0927902c8d66895aa0')]:
        assert sha256((path/(name+'.csv')).read_bytes()).hexdigest()==d
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==6 and g.passed.eq(1).all()
    return pd.read_csv(path/'support.csv')


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,on,limits=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+tuple(k+'_'+t for k in r.KEYS for t in r.variants(k))
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    for k in r.KEYS:
        prefix=k+'_'
        effects=r.effects(y,v,on,limits[k],new[prefix+'P'],new[prefix+'F'])
        u,p0,f=[loss[prefix+t] for t in 'UPF']
        assert abs(effects['gain']-(p0-f))<1.e-11
        w=loss['H_W']
        out['effects'].append(dict(**key,signal=k,**effects,xu=loss['XP']-u,up=u-p0,
                                   pw=p0-w if k=='H' else 0.,wf=w-f if k=='H' else 0.))


def branch(tag,yr,ref,parent,out,buffer,release):
    frame=source(f'{yr}-12-31')
    rows=cache768.load(tag)
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    archive={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        prior=ref[(ref.branch==tag)&(ref.block==str(b))]
        z,feat,_=before.queries(frame,s,rows,prior)
        for h,old in archive.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            xp=base['XP']
            rec=prior[(prior.h==h)&(prior.signal=='d')].iloc[0]
            assert prev.support(old,start)['n']==rec.n
            past=data.by_name(old,start)
            if release:
                issued=r.apply(past,feat,xp)
            y,v=p.labels(panel,s,names,h)
            dates=set()
            live=ready=0
            for j,item in enumerate(past):
                fields,t=data.profile(item,feat[:,j],y[:,j])
                dates.update(t.tolist())
                live+=int(fields['n']>=2)
                ready+=int(fields['eligible']>0)
            active=rec.strict and len(dates)>=22 and live==ready==17
            record=dict(**key,days=len(dates),names=live,ready=ready,active=int(active))
            assert record==parent.iloc[len(out['support'])].to_dict()
            out['support'].append(record)
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                old.append(r.sample(names,s,y,v,z,feat,xp,end+np.timedelta64(1,'D')))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for k in r.KEYS:
            rule=k+'_F'
            controls=['XP']+[k+'_'+v for v in r.variants(k) if v!='F']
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
    guard(768,check,770)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue770.py'],check=True)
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
    out={k:[] for k in ('support','effects','ledger','groups')}
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,parent,out,buf,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==54
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(before.gates(a))
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==972 and len(result['effects'])==162 and result['gate'].passed.eq(1).all()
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
