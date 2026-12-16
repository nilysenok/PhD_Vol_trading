"""K819. Levels and switches on immutable past parental predictions."""
from hashlib import sha256
import io
import os
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,metrics
from .screen614 import evaluate
from .screen686 import blocks,pack
from .screen777 import inputs
from . import pair591 as p,cache621,queue816 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_816'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,params=issued
    assert not set(new).intersection(base)
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+r.LABELS
    assert len(forecasts)==37 and len(new)==32
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    for k in new:
        e=r.fit.effects(y,forecasts['XP'],np.log(new[k]/forecasts['XP']))
        assert abs(e['signal']+e['offset']-e['cost']-loss['XP']+loss[k])<1.e-11
        out['effects'].append(dict(**key,rule=k,**e))
    for k in r.ORDER:
        q=metrics(y,forecasts[k])[0]
        vals={}
        for ref,label in [('XP','xp'),(r.own(k),'own')]:
            delta=(metrics(y,forecasts[ref])[0]-q)/(17*(y>0).sum(0))
            vals[label]=delta.sum(1)
            assert abs(vals[label].sum()-loss[ref]+loss[k])<1.e-11
            if label=='own' and k.startswith('Z'):
                stats=r.switches(y,base['B'],base['XP'],new[ref],new[k],delta)
                out['switches'].append(dict(**key,rule=k,**stats))
        if year:
            out['days'].extend(dict(**key,rule=k,date=str(day),xp=xp,own=own)
                               for day,xp,own in zip(s,vals['xp'],vals['own']))


def branch(tag,yr,out,buffer,release):
    path=ROOT/'early_815'
    for k,expected in [('detail','7f85f5d887ec1597603bd11cb7b9a15737c3ac2afb83967f27d88eaf2d7150fc'),
                       ('blocks','c5fd3e4f8558e0d6de081fb9076310083748396b428e434624e6954d95ef3e01'),
                       ('gate','ed5c502c325ef9989fee655a24c80ef3cea752a8281a772417c8d07e60685fcc')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==expected
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==18 and g.passed.eq(1).all()
    ref=pd.read_csv(path/'blocks.csv',dtype={'block':str}).set_index(['branch','block','h'])
    path=ROOT/'early_801/ledger.csv'
    assert sha256(path.read_bytes()).hexdigest()=='dab0562f705ca0e021efe5d987f7b26f783568bd6b77ea560113f19c67888c78'
    idx=pd.read_csv(path,dtype={'block':str},usecols=['branch','block','h','rule','sha256'])
    idx=idx.set_index(['branch','block','h','rule'])
    frame,names,dates,_,_=inputs(tag,yr)
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        spans[b]=np.flatnonzero((dates>=start)&(dates<=end))
    bases,_=cache621.load(tag)
    history={h:[] for h in (1,5,22)}
    for b,ii in spans.items():
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[ii]
        panel=frame[frame.date<=pd.Timestamp(end)]
        hist=r.grid.history(panel,names,s)
        level=bases[tag,1,str(b)]['B']
        for pos in (0,-1):
            before=panel[panel.date<pd.Timestamp(s[pos])]
            np.testing.assert_array_equal(level[pos],p.query(before,s[[pos]],names)['B'][0])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            for name in ['B','XP']:
                assert sha256(base[name].astype('<f8').tobytes()).hexdigest()==idx.loc[(tag,str(b),h,name),'sha256']
            fields=r.grid.measure(hist,level,xp)
            code=sha256(fields.tobytes()).hexdigest()
            assert code==ref.loc[(tag,str(b),h),'sha256']
            z,ok=r.transform(hist,level,xp)
            for pos in (0,-1):
                prefix=r.grid.history(panel[panel.date<pd.Timestamp(s[pos])],names,s[[pos]])
                z1,m1=r.transform(prefix,level[[pos]],xp[[pos]])
                np.testing.assert_array_equal(m1,ok[[pos]])
                np.testing.assert_array_equal(z1,z[[pos]])
            info,rows,state=r.eligible(old,start)
            issued=None
            if release:
                issued=r.apply(state,rows,z,ok,level,xp,names)
            y,v=p.labels(panel,s,names,h)
            for j,name in enumerate(names):
                axis=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
                ix=axis.searchsorted(s)
                good=(ix+h<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
                np.testing.assert_array_equal(good,~np.isnat(v[:,j]))
                np.testing.assert_array_equal(axis[ix[good]+h],v[good,j])
            mask=trainer.trainmask(names,y,v)&ok
            ready=int(((y>0)&ok).any(axis=0).sum())
            out['support'].append(dict(**key,**info,ready=ready,active=int(state is not None and ready==17),sha256=code))
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                d,i=np.where(mask)
                assert ((v[mask]>s[d])&(v[mask]<=end)).all()
                old.append((s[d],v[mask],i,z[mask],r.matured(y,mask,xp,issued)))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            prefix='Z' if rule.startswith('Z') else ''
            controls=['XP']+[prefix+k for k in r.WIDTH]+[rule[:-1]+m for m in ('G','Dg','C')]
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
    guard(816,check,816)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (796,815,816)]],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','switches','params','ledger','groups','days')}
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
        assert len(result['ledger'])==1998 and len(result['effects'])==1728 and len(result['params'])==14688
        assert len(result['switches'])==162 and result['gate'].passed.eq(1).all()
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
