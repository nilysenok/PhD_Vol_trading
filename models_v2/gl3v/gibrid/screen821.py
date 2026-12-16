"""K824. Individual and transferred response to donor modes."""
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
from .screen820 import recover
from .screen777 import inputs
from . import pair591 as p,cache621,queue821 as r,queue820 as prior,queue796 as fit
from . import queue746 as trainer,screen769

DIR=ROOT/'early_821'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,params=issued
    assert not set(new).intersection(base)
    forecasts=dict(**base,**new)
    assert tuple(forecasts)==prior.RULES+tuple(r.RULES)
    assert len(forecasts)==10 and len(new)==5
    hashes={k:pack(buffer,x) for k,x in forecasts.items()}
    table=dict(ledger=[],groups=[])
    evaluate(names,s,year,y,forecasts,p.query(panel,s,names)['t'],hashes,table)
    loss={a['rule']:a['loss'] for a in table['ledger']}
    for field,items in table.items():
        out[field].extend(dict(**key,**a) for a in items)
    out['fit'].extend(dict(**key,**a) for a in params)
    for k in new:
        e=fit.effects(y,forecasts['L_J'],np.log(new[k]/forecasts['L_J']))
        assert abs(e['signal']+e['offset']-e['cost']-loss['L_J']+loss[k])<1.e-11
        out['effects'].append(dict(**key,rule=k,**e))
    for k in r.ORDER:
        q=metrics(y,forecasts[k])[0]
        vals={}
        for ref,label in [('L_J','base'),('D','own')]:
            delta=(metrics(y,forecasts[ref])[0]-q)/(17*(y>0).sum(0))
            vals[label]=delta.sum(1)
            assert abs(vals[label].sum()-loss[ref]+loss[k])<1.e-11
        if year:
            out['days'].extend(dict(**key,rule=k,date=str(day),base=xp,own=own)
                               for day,xp,own in zip(s,vals['base'],vals['own']))


def branch(tag,yr,book,refs,out,release,buf,old):
    frame,names,dates,_,_=inputs(tag,yr)
    past=[]
    for block in blocks(yr):
        b=str(block)
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        panel=frame[frame.date<=pd.Timestamp(end)]
        s=dates[(dates>=start)&(dates<=end)]
        bases=[book[tag,b,h] for h in prior.H]
        x,codes=prior.build(panel,names,s,grid.history(panel,names,s)[-1].sum(-1)>=9)
        sha=sha256(codes.tobytes()).hexdigest()
        ok=codes[:,:,30]==1
        for pos in (0,-1):
            prefix=panel[panel.date<pd.Timestamp(s[pos])]
            recent=grid.history(prefix,names,s[[pos]])
            val,stat=prior.build(prefix,names,s[[pos]],recent[-1].sum(-1)>=9)
            np.testing.assert_array_equal(stat,codes[[pos]])
            np.testing.assert_array_equal(val,x[[pos]])
            np.testing.assert_array_equal(p.query(prefix,s[[pos]],names)['B'][0],bases[0]['B'][pos])
        prepared=r.observations(past,start,x,ok)
        for pos in (0,-1):
            single=r.observations(past,start,x[[pos]],ok[[pos]])
            np.testing.assert_array_equal(single[2],prepared[2][[pos]])
        info,_,distinct,sign,enabled,_,_=prepared[0]
        trials=[r.train(prepared,z,names) for z in range(3)]
        if release:
            issued=[r.issue(trial[-1],names,a['L_J']) for trial,a in zip(trials,bases)]
        labels=[]
        for z,h in enumerate(prior.H):
            assert refs.loc[(tag,b,h),'sha256']==sha
            np.testing.assert_array_equal(bases[0]['B'],bases[z]['B'])
            y,v=p.labels(panel,s,names,h)
            for j,name in enumerate(names):
                axis=panel.loc[panel.ticker==name,'date'].to_numpy('datetime64[D]')
                ix=axis.searchsorted(s)
                good=(ix+h<len(axis))&(s==axis[ix.clip(max=len(axis)-1)])
                np.testing.assert_array_equal(good,~np.isnat(v[:,j]))
                np.testing.assert_array_equal(axis[ix[good]+h],v[good,j])
            labels.append((y,v))
        for z,h in enumerate(prior.H):
            key=dict(branch=tag,block=b,h=h)
            y,v=labels[z]
            ready=((y>0)&ok).any(axis=0).sum()
            for k,channel in enumerate(prior.CHANNELS):
                expected=old.loc[(tag,b,h,channel)]
                for col,val in dict(**info,distinct=distinct[k],oriented=(sign[z,:,k]!=0).sum(),
                                    ready=ready,active=int(enabled[z,k] and ready==17),sha256=sha).items():
                    assert expected[col]==val
            meta,table,supported,_=trials[z]
            out['support'].append(dict(**key,**meta,ready=ready,active=int(supported and ready==17),sha256=sha))
            out['history'].extend(dict(**key,**item) for item in table)
            if release:
                base={rule:bases[z][rule] for rule in prior.RULES}
                score(key,out,issued[z],buf,names,s,y,v,panel,base,b==str(yr))
        if b!=str(yr):
            mask=ok&np.logical_and.reduce([trainer.trainmask(names,*a) for a in labels])
            d,i=np.where(mask)
            v1,v5,v22=[v[mask] for _,v in labels]
            assert ((s[d]<v1)&(v1<v5)&(v5<v22)&(v22<=end)).all()
            rho=np.column_stack([y[mask]/a['L_J'][mask] for (y,_),a in zip(labels,bases)])
            past.append((s[d],np.column_stack([v1,v5,v22]),i,x[mask],rho))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            controls=['XP','T0','C_J','L_J','D','A']
            def advantage(x):
                return x[rule]+1.e-12<x[controls].min(axis=1)
            names=int(advantage(groups).sum())
            win=table.set_index('block').active.astype(bool)
            win &= advantage(a[mask].pivot(index='block',columns='rule',values='loss'))
            for field in ('mae','rmse'):
                z=a[mask].pivot(index='block',columns='rule',values=field)
                win &= (z[rule]<=z.XP)&(z[rule]<=z.L_J)
            q=win.index.str.contains('Q')
            wins=win[q].sum()
            outer=int(win[~q].item())
            yield dict(branch=tag,h=h,rule=rule,wins=wins,outer=outer,names=names,
                       passed=int(wins*4>=q.sum()*3 and outer and names>=9))


def run(check,release):
    guard(819,check,821)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (819,820,821)]],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv','history.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','history','effects','fit','ledger','groups','days')}
    book,refs=recover()
    path=ROOT/'early_820'/'support.csv'
    assert sha256(path.read_bytes()).hexdigest()=='d6d444bc8815d01e104ba63a927a1bacf5f7c3a081a22459e487b5afdf51c1d7'
    old=pd.read_csv(path,keep_default_na=False).set_index(['branch','block','h','channel']).sort_index()
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,book,refs,out,release,buf,old)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==54 and len(result['history'])==918
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(screen769.gates(a))
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==540 and len(result['effects'])==270 and len(result['fit'])==4590
        assert result['gate'].passed.eq(1).all()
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
