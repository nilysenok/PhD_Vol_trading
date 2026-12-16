"""K822. Group dispersion, third power and lag under common controls."""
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
from . import queue815 as grid
from .screen817 import recover
from .screen777 import inputs
from . import pair591 as p,cache621,queue819 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_819'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,params,counts=issued
    assert not set(new).intersection(base)
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+('T0',)+r.LABELS
    assert len(forecasts)==27 and len(new)==21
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
    if year:
        out['counts'].extend(dict(**key,**a) for a in counts)
    for k in r.ORDER:
        q=metrics(y,forecasts[k])[0]
        vals={}
        for ref,label in [('XP','xp'),('O_J' if k=='C_J' else 'C_J','own')]:
            delta=(metrics(y,forecasts[ref])[0]-q)/(17*(y>0).sum(0))
            vals[label]=delta.sum(1)
            assert abs(vals[label].sum()-loss[ref]+loss[k])<1.e-11
        if year:
            out['days'].extend(dict(**key,rule=k,date=str(day),xp=xp,own=own)
                               for day,xp,own in zip(s,vals['xp'],vals['own']))


def branch(tag,yr,out,buffer,release,book,refs):
    frame,names,dates,_,_=inputs(tag,yr)
    bases,_=cache621.load(tag)
    history={h:[] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[(dates>=start)&(dates<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        hist=grid.history(panel,names,s)
        joint=hist[-1].sum(-1)>=9
        z,codes=r.build(panel,names,s,joint)
        for pos in (0,-1):
            short=panel[panel.date<pd.Timestamp(s[pos])]
            recent=grid.history(short,names,s[[pos]])
            val,stat=r.build(short,names,s[[pos]],recent[-1].sum(-1)>=9)
            np.testing.assert_array_equal(stat,codes[[pos]])
            np.testing.assert_array_equal(val,z[[pos]])
            np.testing.assert_array_equal(bases[tag,1,str(b)]['B'][pos],p.query(short,s[[pos]],names)['B'][0])
        ok=codes[:,:,30]==1
        code=sha256(codes.tobytes()).hexdigest()
        out['history'].extend(dict(branch=tag,block=str(b),**row) for row in r.describe(names,codes))
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            idx=(tag,str(b),h)
            a=book[idx]
            base=dict(bases[tag,h,str(b)],T0=a['T0'])
            for k in cache621.PARENTS:
                np.testing.assert_array_equal(a[k],base[k])
            fields=grid.measure(hist,a['B'],a['XP'])
            assert sha256(fields.tobytes()).hexdigest()==refs['support'].loc[idx,'sha256']
            info,rows,state=r.eligible(old,start)
            if release:
                issued=r.apply(state,rows,z,ok,a['T0'],names)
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
                old.append((s[d],v[mask],i,z[mask],y[mask]/a['T0'][mask] if release else np.zeros(len(d))))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            controls=['XP','T0']+['O_'+k for k in r.PEN]+[rule[:-1]+m for m in ('G','Dg')]
            controls+=dict(C_J=['H_J'],D_J=['C_J','V_J'],L_J=['C_J','W_J'])[rule]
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
    guard(819,check,819)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (796,815,819)]],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv','history.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','history','effects','counts','params','ledger','groups','days')}
    book,refs=recover()
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out,buf,release,book,refs)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==54 and len(result['history'])==306
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(screen769.gates(a))
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==1458 and len(result['effects'])==1134 and len(result['params'])==19278
        assert len(result['counts'])==126 and result['gate'].passed.eq(1).all()
        result['decision']=pd.DataFrame(decision(a,result))
        files['storage.txt']=f'<f8 C {len(stream)} {sha256(stream).hexdigest()}\n'.encode()
    files.update({k+'.csv':a.to_csv(index=False).encode() for k,a in result.items()})
    DIR.mkdir(exist_ok=True)
    for k,data in files.items():
        path=DIR/k
        if check or release and k in ('support.csv','gate.csv','history.csv'):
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
