"""K812. Marginal variation and nested directional contrasts."""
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
from .screen762 import read
from . import pair591 as p,cache621,queue809 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_809'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params=issued
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==cache621.PARENTS+r.LABELS
    assert len(forecasts)==33 and len(new)==28
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['params'].extend(dict(**key,**a) for a in params)
    for k,b in stakes.items():
        e=r.effects(y,forecasts['XP'],b)
        assert abs(e['signal']+e['offset']-e['cost']-loss['XP']+loss[k])<1.e-11
        out['effects'].append(dict(**key,rule=k,**e))
    if year:
        for k in r.ORDER:
            q=metrics(y,forecasts[k])[0]
            vals={}
            for ref,label in [('XP','xp'),('O_J' if k=='A_J' else 'A_J','own')]:
                delta=(metrics(y,forecasts[ref])[0]-q)/(17*(y>0).sum(0))
                vals[label]=delta.sum(1)
                assert abs(vals[label].sum()-loss[ref]+loss[k])<1.e-11
            out['days'].extend(dict(**key,rule=k,date=str(day),xp=xp,own=own)
                               for day,xp,own in zip(s,vals['xp'],vals['own']))
    for k in r.ORDER:
        zero,level=loss['O_Dg'],loss['O_J']
        own=loss[k[:-1]+'Dg']
        out['contrasts'].append(dict(**key,rule=k,input=zero-own,joint=zero-level,
                                     interaction=own+level-zero-loss[k]))


def branch(tag,yr,out,buffer,release):
    path=ROOT/'early_808'
    for k,expected in [('blocks','9491387d874f80eba8ada1e2804d7998c779455715ce6fcdb38500fb722a2d3b'),
                       ('gate','ae1bce140117b62deec9e11ad08fd4055a0c1a5fb5c477e7d59089ae378c0a7f')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==expected
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==6 and g.passed.eq(1).all()
    ref=pd.read_csv(path/'blocks.csv',dtype={'block':str}).set_index(['branch','block'])
    path=ROOT/'early_801/ledger.csv'
    assert sha256(path.read_bytes()).hexdigest()=='dab0562f705ca0e021efe5d987f7b26f783568bd6b77ea560113f19c67888c78'
    idx=pd.read_csv(path,dtype={'block':str},usecols=['branch','block','h','rule','sha256'])
    idx=idx.set_index(['branch','block','h','rule'])
    frame,inputs=read(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    dates=np.unique(frame.date.to_numpy('datetime64[D]'))
    dates=dates[dates>=np.datetime64('2015-01-01')]
    features=np.empty((len(dates),17,55),dtype='<i8')
    spans={}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        spans[b]=np.flatnonzero((dates>=start)&(dates<=end))
    for j,name in enumerate(names):
        axis=frame.loc[frame.ticker==name,'date'].to_numpy('datetime64[D]')
        bars=inputs[name]
        features[:,j]=r.grid.personal(axis,r.grid.measure(bars,axis),dates)
        for ii in spans.values():
            for pos in ii[[0,-1]]:
                day=dates[pos]
                before=axis[axis<day]
                x=bars[bars.timestamp<pd.Timestamp(day)]
                # The last 22 eligible days and the query day determine this feature.
                grid=r.grid.measure(x,before)
                ready=((grid!=r.grid.NA)&(grid!=0)).any(1)&(before!=r.grid.BAD)
                past=np.flatnonzero(ready[:-1])
                k=past[-22] if len(past)>=22 else 0
                a=r.grid.personal(before[k:],grid[k:],dates[[pos]])
                np.testing.assert_array_equal(a[0],features[pos,j])
    bases,_=cache621.load(tag)
    history={h:[] for h in (1,5,22)}
    for b,ii in spans.items():
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[ii]
        panel=frame[frame.date<=pd.Timestamp(end)]
        data=features[ii]
        code=sha256(data.tobytes()).hexdigest()
        assert code==ref.loc[(tag,str(b)),'sha256']
        level=bases[tag,1,str(b)]['B']
        for pos in (0,-1):
            before=panel[panel.date<pd.Timestamp(s[pos])]
            np.testing.assert_array_equal(level[pos],p.query(before,s[[pos]],names)['B'][0])
        z,ok=r.transform(data,level)
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            for name in ['B','XP']:
                assert sha256(base[name].astype('<f8').tobytes()).hexdigest()==idx.loc[(tag,str(b),h,name),'sha256']
            info,rows,state=r.eligible(old,start)
            if release:
                issued=r.apply(state,rows,z,ok,xp,names)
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
                old.append((s[d],v[mask],i,z[mask],y[mask]/xp[mask] if release else np.zeros(len(d))))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            controls=['XP']+['O_'+k for k in r.PEN]+[rule[:-1]+k for k in r.PEN[:-1]]
            controls+=dict(A_J=['H_J'],R_J=['A_J','M_J'],S_J=['A_J','D_J'])[rule]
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
    guard(807,check,809)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (796,807,808,809)]],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','contrasts','params','ledger','groups','days')}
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
        assert len(result['ledger'])==1782 and len(result['effects'])==1512 and len(result['params'])==25704
        assert len(result['contrasts'])==162 and result['gate'].passed.eq(1).all()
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
