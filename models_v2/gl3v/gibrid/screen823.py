"""K826. Validate all former supports, use only completed quarters."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard,source
from .screen777 import blocks,cache621
from .screen820 import recover
from . import pair591 as p,queue815 as grid,queue820 as prior,queue821 as step
from . import queue823 as r,queue746 as train

DIR=ROOT/'early_823'


def frozen(name,expected,extra=()):
    path=ROOT/'early_821'/name
    assert sha256(path.read_bytes()).hexdigest()==expected
    table=pd.read_csv(path,keep_default_na=False,float_precision='round_trip')
    return table.set_index(['branch','block','h',*extra],verify_integrity=True).sort_index()


def branch(tag,yr,book,refs,out,old,hist):
    frame=source(f'{yr}-12-31')
    frame=frame.loc[frame.date<pd.Timestamp(yr,1,1)]
    names=sorted(frame.ticker.unique())
    dates=np.unique(frame.date.to_numpy('datetime64[D]'))
    past=[]
    for block in blocks(yr):
        b=str(block)
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        if b==str(yr):
            x=np.zeros((0,17,25))
            ok=np.zeros((0,17),bool)
            sha=old.loc[(tag,b,1),'sha256']
        else:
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
        prepared=step.observations(past,start,x,ok)
        for pos in ((0,-1) if len(x) else ()):
            single=step.observations(past,start,x[[pos]],ok[[pos]])
            np.testing.assert_array_equal(single[2],prepared[2][[pos]])
        info,_,distinct,sign,enabled,_,_=prepared[0]
        trials=[step.train(prepared,z,names) for z in range(3)]
        for z,h in enumerate(prior.H):
            key=dict(branch=tag,block=b,h=h)
            meta,table,supported,_=trials[z]
            idx=(tag,b,h)
            expected=old.loc[idx]
            assert refs.loc[idx,'sha256']==expected.sha256==sha
            assert expected.active==int(supported and expected.ready==17)
            for k,val in meta.items():
                assert expected[k]==val
            cmp=pd.DataFrame(table).set_index('ticker')
            pd.testing.assert_frame_equal(cmp,hist.loc[idx],rtol=1.e-11,atol=1.e-11)
            values,summary=r.collect(prepared,z,names,table)
            out['personal'].extend(dict(**key,**a) for a in values)
            out['support'].append(dict(**key,**info,active_names=meta['active_names'],active=expected.active,**summary))
        print(tag,b,flush=True)
        if b==str(yr):
            continue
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
        mask=ok&np.logical_and.reduce([train.trainmask(names,*a) for a in labels])
        d,i=np.where(mask)
        v1,v5,v22=[v[mask] for _,v in labels]
        assert ((s[d]<v1)&(v1<v5)&(v5<v22)&(v22<=end)).all()
        rho=np.column_stack([y[mask]/a['L_J'][mask] for (y,_),a in zip(labels,bases)])
        past.append((s[d],np.column_stack([v1,v5,v22]),i,x[mask],rho))


def gates(table):
    for (tag,h),a in table.groupby(['branch','h']):
        q=a.block.str.contains('Q')
        for channel in r.CH:
            passed=(a[channel]>=9)&a.active.eq(1)
            wins=passed[q].sum()
            outer=int(passed[~q].item())
            yield dict(branch=tag,h=h,channel=channel,wins=wins,outer=outer,
                       passed=int(wins*4>=3*q.sum() and outer))


def run(check):
    guard(822,check,823)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (821,823)]],check=True)
    old=frozen('support.csv','287953b4bcc4044e0aa672e4e168049cd8b803d2cb0dd0f85b9a4cbe65603f63')
    hist=frozen('history.csv','233c01373a095bcf65313f059fce87bc03bd20c97bacabd41ad3defe6b4d03ad',['ticker'])
    book,refs=recover()
    out=dict(personal=[],support=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,book,refs,out,old,hist)
    tables={k:pd.DataFrame(a) for k,a in out.items()}
    for table in tables.values():
        sub=table[table.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    tables['gate']=pd.DataFrame(gates(tables['support']))
    assert [len(a) for a in tables.values()]==[918,54,18]
    DIR.mkdir(exist_ok=True)
    for k,table in tables.items():
        path=DIR/(k+'.csv')
        assert np.isfinite(table.select_dtypes('number')).all().all()
        contents=table.to_csv(index=False).encode()
        if check:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:
                f.write(contents)
        print(k,len(table),sha256(contents).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv)
