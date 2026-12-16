"""K823. Horizon attribution on earlier issues, without adding any forecast."""
from hashlib import sha256
import sys
import subprocess
import numpy as np
import pandas as pd
from .screen591 import ROOT,guard
from .screen777 import inputs,blocks,cache621
from . import pair591 as p,queue815 as grid,queue820 as r,queue746 as train

DIR=ROOT/'early_820'


def recover():
    base=ROOT/'early_819'
    tables={}
    for name,expected in {
        'ledger':'ae8dfff580b8e8ee090d3884a1438b84794aa17db6fa20538c60c0f9f4b956d0',
        'support':'098dd6579b8954cacbdea220d85d55e3f1bb186a5f2472f2e17380a450d56ad6',
        'history':'7bcc85852f8f49af302cce8203425c87bf35591bb3d4dab29c6a4d4b33d294ca',
        'gate':'7e24ff2bb77611d7f5422574cce9eee92d40b51c7ad7ccb05aab9c6d424da6e5'}.items():
        path=base/(name+'.csv')
        assert sha256(path.read_bytes()).hexdigest()==expected
        tables[name]=pd.read_csv(path,dtype={'block':str},float_precision='round_trip')
    assert tables['gate'].passed.eq(1).all()
    raw=subprocess.check_output([sys.executable,'-W','error','-m','models_v2.gl3v.gibrid.screen819',
                                 '--release','--check','--stream'])
    assert len(raw)==16634160 and len(tables['ledger'])==1458
    assert sha256(raw).hexdigest()=='5758bdd354e2e76d5b04be6e11777752be8729fd25e6e0054a31d58345d691be'
    pos=0
    book={}
    for row in tables['ledger'].itertuples():
        size=row.days*17*8
        data=raw[pos:pos+size]
        pos+=size
        assert sha256(data).hexdigest()==row.sha256
        key=(row.branch,row.block,row.h)
        group=book.setdefault(key,{})
        assert row.rule not in group
        group[row.rule]=np.frombuffer(data,dtype='<f8').reshape(row.days,17)
    assert pos==len(raw) and len(book)==54
    keys=['branch','block','h']
    return book,tables['support'].set_index(keys).sort_index()


def branch(tag,yr,book,refs,out,release):
    frame,names,dates,_,_=inputs(tag,yr)
    past=[]
    for block in blocks(yr):
        b=str(block)
        start,end=np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        panel=frame[frame.date<=pd.Timestamp(end)]
        s=dates[(dates>=start)&(dates<=end)]
        bases=[book[tag,b,h] for h in r.H]
        x,codes=r.build(panel,names,s,grid.history(panel,names,s)[-1].sum(-1)>=9)
        sha=sha256(codes.tobytes()).hexdigest()
        ok=codes[:,:,30]==1
        for pos in (0,-1):
            prefix=panel[panel.date<pd.Timestamp(s[pos])]
            recent=grid.history(prefix,names,s[[pos]])
            val,stat=r.build(prefix,names,s[[pos]],recent[-1].sum(-1)>=9)
            np.testing.assert_array_equal(stat,codes[[pos]])
            np.testing.assert_array_equal(val,x[[pos]])
            np.testing.assert_array_equal(p.query(prefix,s[[pos]],names)['B'][0],bases[0]['B'][pos])
        prepared=r.prepare(past,start,x,ok)
        info,_,distinct,sign,enabled,_,_=prepared
        labels=[]
        for z,h in enumerate(r.H):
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
        t=p.query(panel,s,names)['t']
        for z,h in enumerate(r.H):
            ready=((labels[z][0]>0)&ok).any(axis=0).sum()
            for k,channel in enumerate(r.CHANNELS):
                key=dict(branch=tag,block=b,h=h,channel=channel)
                out['support'].append(dict(**key,**info,distinct=distinct[k],oriented=(sign[z,:,k]!=0).sum(),
                                           ready=ready,active=int(enabled[z,k] and ready==17),sha256=sha))
                if release:
                    r.report(prepared,key,z,s,t,names,labels,bases,out)
        if b!=str(yr):
            mask=ok&np.logical_and.reduce([train.trainmask(names,*a) for a in labels])
            d,i=np.where(mask)
            v1,v5,v22=[v[mask] for _,v in labels]
            assert ((s[d]<v1)&(v1<v5)&(v5<v22)&(v22<=end)).all()
            rho=np.column_stack([y[mask]/a['L_J'][mask] for (y,_),a in zip(labels,bases)])
            past.append((s[d],v22,i,x[mask],rho))
        print(tag,b,flush=True)


def gates(table,scores=None):
    if scores is not None:
        cols=['branch','block','h','channel']
        data=scores[scores.rule=='L_J'].copy()
        data['stable']=(data.score-data.peak.clip(lower=0)>1.e-12)&(data.positive>=9)
        table=table.merge(data.groupby(cols).stable.all().reset_index(),on=cols,validate='1:1')
        table['active']*=table['stable'].astype(int)
    for (tag,h),data in table.groupby(['branch','h']):
        for channel in r.CHANNELS:
            a=data[data.channel==channel]
            q=a.block.str.contains('Q')
            wins=a.loc[q,'active'].sum()
            outer=a.loc[~q,'active'].item()
            yield dict(branch=tag,h=h,channel=channel,wins=wins,outer=outer,
                       passed=int(wins*4>=3*q.sum() and outer))


def run(check,release):
    guard(819,check,820)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q',*[f'tests/gl3v_gibrid/test_queue{n}.py' for n in (819,820)]],check=True)
    frozen=('support','gate')
    if release:
        assert pd.read_csv(DIR/'gate.csv').passed.eq(1).all()
        for k in frozen:
            path=DIR/(k+'.csv')
            assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))],
                                           cwd=ROOT.parents[2])==path.read_bytes()
    book,refs=recover()
    out=dict(support=[],personal=[],scores=[],groups=[])
    for tag,yr in cache621.ENDS.items():
        branch(tag,yr,book,refs,out,release)
    tables={k:pd.DataFrame(a) for k,a in out.items() if a}
    for table in tables.values():
        sub=table[table.block.str.startswith('2015Q')].drop(columns='branch')
        assert len(sub.drop_duplicates())*2==len(sub)
    tables['gate']=pd.DataFrame(gates(tables['support']))
    assert len(tables['support'])==162 and len(tables['gate'])==18
    if release:
        assert len(tables['personal'])==2754 and len(tables['scores'])==1620
        tables['decision']=pd.DataFrame(gates(tables['support'],tables['scores']))
    DIR.mkdir(exist_ok=True)
    for k,table in tables.items():
        path=DIR/(k+'.csv')
        assert np.isfinite(table.select_dtypes('number')).all().all()
        contents=table.to_csv(index=False).encode()
        if check or release and k in frozen:
            assert path.read_bytes()==contents
        else:
            with path.open('xb') as f:
                f.write(contents)
        print(k,len(table),sha256(contents).hexdigest())


if __name__=='__main__':
    run('--check' in sys.argv,'--release' in sys.argv)
