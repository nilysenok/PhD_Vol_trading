"""K800. Effects of scale, breadth and within-group concentration."""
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
from .screen774 import sha
from . import queue795 as ranks,queue796 as joint
from . import pair591 as p,cache621,queue797 as r
from . import queue746 as trainer,screen769

DIR=ROOT/'early_797'


def score(key,out,issued,buffer,names,s,y,v,panel,base,year):
    new,stakes,params=issued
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
    for k,b in stakes.items():
        e=r.effects(y,forecasts['XP'],b)
        assert abs(e['signal']+e['offset']-e['cost']-loss['XP']+loss[k])<1.e-11
        out['effects'].append(dict(**key,rule=k,**e))
    for k in r.ORDER:
        zero,level=loss['Z_Dg'],loss['Z_J']
        own=loss[k[:-1]+'Dg']
        out['contrasts'].append(dict(**key,rule=k,input=zero-own,joint=zero-level,
                                     interaction=own+level-zero-loss[k]))


def branch(tag,yr,out,buffer,release):
    path=ROOT/'early_795'
    for k,expected in [('blocks','d03f0e07c2304fdb08d9fdc52dfe117de05f6f4dc3b18bf1f95b5896a2752bb1'),
                       ('gate','ad1d6a37647d4bdfcd17d2c43570523fe719dfa4e99f551966689c748611b491')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==expected
    g=pd.read_csv(path/'gate.csv')
    assert len(g)==6 and g.passed.eq(1).all()
    ref=pd.read_csv(path/'blocks.csv',dtype={'block':str}).set_index(['branch','block'])
    frame=source(f'{yr}-12-31')
    names,dates,rv=ranks.prepare(frame)
    bases,_=cache621.load(tag)
    history={h:[] for h in (1,5,22)}
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=dates[(dates>=start)&(dates<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        data,_=ranks.query(dates,rv,s)
        code=sha(data)
        assert code==ref.loc[(tag,str(b)),'sha256']
        for pos in [0,len(s)-1]:
            prefix=dates<s[pos]
            a,_=ranks.query(dates[prefix],rv[prefix],s[[pos]])
            np.testing.assert_array_equal(a[0],data[pos])
        prior,ok=joint.transform(data)
        extra=r.query(dates,rv,s)
        for pos in [0,len(s)-1]:
            prefix=dates<s[pos]
            np.testing.assert_array_equal(extra[pos],r.query(dates[prefix],rv[prefix],s[[pos]])[0])
        for j in range(len(names)):
            masked=rv.copy()
            masked[:,j]=np.nan
            foreign=r.query(dates,masked,s)
            np.testing.assert_allclose(foreign[:,j,2:],extra[:,j,2:],rtol=0.,atol=1.e-13)
        z=r.augment(np.concatenate([prior[:,:,:5],extra],axis=-1))
        train=np.concatenate([prior,extra],axis=-1)
        level=bases[tag,1,str(b)]['B']
        np.testing.assert_array_equal(level,p.query(panel,s,names)['B'])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=bases[tag,h,str(b)]
            np.testing.assert_array_equal(level,base['B'])
            xp=base['XP']
            info,rows,state,varied=r.eligible(old,start)
            if release:
                issued=r.apply(state,rows,z,ok,xp,names)
            y,v=p.labels(panel,s,names,h)
            mask=trainer.trainmask(names,y,v)&ok
            ready=int(((y>0)&ok).any(axis=0).sum())
            out['support'].append(dict(**key,**info,ready=ready,
                active=int(info['days']>=22 and info['names']==17 and info['active_names']>=9
                           and info['varied']==10 and ready==17),sha256=code,
                varied_new=varied,active_new=int(state is not None and ready==17)))
            if release:
                score(key,out,issued,buffer,names,s,y,v,panel,base,str(b)==str(yr))
            if str(b)!=str(yr):
                d,i=np.where(mask)
                assert ((v[mask]>s[d])&(v[mask]<=end)).all()
                old.append((s[d],v[mask],i,train[mask],y[mask]/xp[mask] if release else np.zeros(len(d))))
        print(tag,b,flush=True)


def decision(support,result):
    a,g=result['ledger'],result['groups']
    for (tag,h),table in support.groupby(['branch','h']):
        mask=(a.branch==tag)&(a.h==h)
        groups=g[(g.branch==tag)&(g.h==h)&(g.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
        for rule in r.ORDER:
            controls=['XP']+['Z_'+k for k in r.PEN]+[rule[:-1]+k for k in r.PEN[:-1]]
            controls+=dict(I_J=[],M_J=['I_J','F_J'],V_J=['M_J','G_J','R_J'])[rule]
            def advantage(x):
                return x[rule]+1.e-12<x[controls].min(axis=1)
            names=int(advantage(groups).sum())
            win=table.set_index('block').active_new.astype(bool)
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
    guard(795,check,797)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue795.py','tests/gl3v_gibrid/test_queue796.py','tests/gl3v_gibrid/test_queue797.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
        for k in ('gate.csv','support.csv'):
            path=DIR/k
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    out={k:[] for k in ('support','effects','contrasts','params','ledger','groups')}
    buf=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,out,buf,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    a=result['support']
    assert len(a)==54
    for frame in result.values():
        same=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    old=ROOT/'early_796'
    assert sha256((old/'support.csv').read_bytes()).hexdigest()=='8d5099aea3923eca8f82908d4b2258dca120af1a6b572ad4d5fae9e3f11a6fa9'
    assert a.iloc[:,:-2].to_csv(index=False).encode()==(old/'support.csv').read_bytes()
    result['gate']=pd.DataFrame(screen769.gates(a.assign(active=a.active_new)))
    files={}
    stream=buf.getvalue()
    if release:
        assert len(result['ledger'])==1998 and len(result['effects'])==1728 and len(result['params'])==29376
        assert len(result['contrasts'])==162 and result['gate'].passed.eq(1).all()
        assert sha256((old/'ledger.csv').read_bytes()).hexdigest()=='47e73a73dab3e0faaee48aaff08b4bf49898a4d354e527b96841860ba08d2e10'
        def select(frame,prefix):
            z=frame[frame.rule.str.startswith(prefix+'_')].copy()
            z.rule=z.rule.str[2:]
            return z.set_index(['branch','block','h','rule']).loss.sort_index()
        current=select(result['ledger'],'Z')
        original=select(pd.read_csv(old/'ledger.csv',dtype={'block':str}),'C')
        assert len(current)==216 and original.index.equals(current.index)
        for (tag,b,h,mode),loss in current.items():
            varied=a[(a.branch==tag)&(a.block==b)&(a.h==h)].varied_new.item()
            if varied==8:
                ref=original.loc[tag,b,h,mode]
                assert abs(loss-ref)<=1.e-11*max(1.,abs(ref))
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
