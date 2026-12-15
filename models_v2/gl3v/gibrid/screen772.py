"""K775. Historical response diagnostics without forecast scores."""
from hashlib import sha256
import sys
import subprocess
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen768 import sha
from . import queue746 as prev,cache621,queue771 as features,queue772 as r,pair591 as p

DIR=ROOT/'early_772'


def inputs():
    path=ROOT/'early_771'
    for k,d in [('moments','3358dbe6f517b13deca5695f13692c01a6784d9626d1eaa5ee3091683cd1d18d'),
                ('support','115fd6c9fd16780edbc6958da08f6bfb94f4b81956f9346e0cff8cd0ff036d4e'),
                ('gate','52ba4a84c8e1f0fad4ae4e80ce78e9545a1d58addb9703b1345e5b2469ebffed')]:
        assert sha256((path/(k+'.csv')).read_bytes()).hexdigest()==d
    gate=pd.read_csv(path/'gate.csv')
    assert len(gate)==6 and gate.fpassed.eq(1).all()
    return pd.read_csv(path/'moments.csv'),pd.read_csv(path/'support.csv')


def diagnostics(old,recent,names,prior,out,key,strict):
    current=r.sums(recent[3],recent[4])
    if old:
        dates,_,tick,z,y=map(np.concatenate,zip(*old))
        train=r.sums(z,y)
    matched=[]
    ready=bool(strict)
    for i,name in enumerate(names):
        past=(train[tick==i],dates[tick==i]) if old else (current[:0],recent[0][:0])
        take=recent[2]==i
        new=(current[take],recent[0][take])
        sides=[]
        for part,pair in [('old',past),('new',new)]:
            model,fields=r.summarize(*pair)
            assert fields['n']==prior.loc[(name,part),'n']
            if part=='old':
                ready &= bool(model['divide'] and model['identified'])
            sides.append(model)
            out['moments'].append(dict(**key,ticker=name,part=part,**fields))
        result=r.compare(*sides)
        matched.append(result)
        out['compare'].append(dict(**key,ticker=name,**result))
    for label,k in zip('SDL','TDL'):
        positive=names_ok=0
        for a in matched:
            agree=a['dot'+k]>1.e-12
            positive+=int(agree)
            if k!='D':
                agree &= a['err'+k]+1.e-12<min(a['errC'],a['err0'])
            names_ok+=int(agree)
        out['support'].append(dict(**key,signal=label,active=int(ready),positive=positive,
                                   names=names_ok,win=int(ready and names_ok>=9)))


def branch(tag,yr,ref,controls,out):
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    history={h:[] for h in (1,5,22)}
    bases,_=cache621.load(tag)
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        f=frame[frame.date<=pd.Timestamp(end)]
        z=features.query(f,s,names)
        block=ref[(ref.branch==tag)&(ref.block==str(b))]
        assert len(block)==102 and block.sha256.eq(sha(z)).all()
        for t in (0,-1):
            short=f[f.date<pd.Timestamp(s[t])]
            assert np.array_equal(features.query(short,s[[t]],names),z[[t]])
        for h,old in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            y,v=p.labels(f,s,names,h)
            xp=bases[tag,h,str(b)]['XP']
            assert xp.shape==y.shape
            for i,name in enumerate(names):
                d=f[f.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            prev.support(old,start)
            prior=block[block.h==h].set_index(['ticker','part'],verify_integrity=True).sort_index()
            cut=end+np.timedelta64(1,'D')
            recent=r.sample(names,s,y,v,z,xp,cut,False)
            diagnostics(old,recent,names,prior,out,key,controls.loc[(tag,str(b),h),'strict'])
            if str(b)!=str(yr):
                old.append(r.sample(names,s,y,v,z,xp,cut,True))
        print(tag,b,flush=True)


def gates(data):
    for (tag,h,k),df in data.groupby(['branch','h','signal']):
        q=df.block.str.contains('Q')
        row=dict(branch=tag,h=h,signal=k)
        for col,w in [('active',''),('win','f')]:
            wins=df.loc[q,col].sum()
            outer=df.loc[~q,col].item()
            row.update({w+'wins':wins,w+'outer':outer,w+'passed':int(wins*4>=q.sum()*3 and outer)})
        yield row


def run(check):
    guard(771,check,772)
    r.mp.dps=65
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue772.py'],check=True)
    ref,controls=inputs()
    controls=controls.set_index(['branch','block','h'],verify_integrity=True).sort_index()
    out=dict(moments=[],compare=[],support=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,ref,controls,out)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    for a in result.values():
        same=a[a.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(same.drop_duplicates())*2==len(same)
    result['gate']=pd.DataFrame(gates(result['support']))
    assert [len(x) for x in result.values()]==[1836,918,162,18]
    DIR.mkdir(exist_ok=True)
    for k,a in result.items():
        payload=a.to_csv(index=False).encode()
        path=DIR/(k+'.csv')
        if check:
            assert path.read_bytes()==payload
        else:
            with path.open('xb') as f:
                f.write(payload)
        print(k,len(a),sha256(payload).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
