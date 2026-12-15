"""K767. Check all origins, feedback delays, calendar and anchor hashes."""
from decimal import getcontext
import sys
import io
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks,pack
from .screen614 import evaluate
from .screen744 import gates
from . import pair591 as p,queue744 as c,queue764b as r,cache621,cache762,cache763,queue762,queue763,queue746 as prev

DIR=ROOT/'early_764b'


def signed():
    card='docs/plany/gibrid/kartochki/K767B_krug764.md'
    if subprocess.check_output(['git','show','27a562696:'+card],cwd=ROOT.parents[2])!=(ROOT.parents[2]/card).read_bytes():
        raise ValueError('K767B')


def merge(base,changes):
    expected=tuple(k+'_'+j for k in 'XVR' for j in 'JPGHNSM')
    if set(base)&set(changes) or tuple(changes)!=expected or tuple(base)!=cache621.PARENTS:
        raise ValueError('rule labels')
    result={**base,**{k:base['XP']/(1+v) for k,v in changes.items()}}
    if len(result)!=26:
        raise ValueError('rule count')
    return result


def load(n,files,rows):
    path=ROOT/f'early_{n}'
    for name,digest in [('files',files),('support',rows)]:
        assert sha256((path/(name+'.csv')).read_bytes()).hexdigest()==digest
    return pd.read_csv(path/'support.csv')


def queries(frame,s,rows,origin,meta,tag,block):
    a=origin.query(frame,rows,s)
    code=sha256(a.tobytes()).hexdigest()
    old=meta[(meta.branch==tag)&(meta.block==str(block))]
    assert len(old) and old.sha256.eq(code).all()
    for t in (0,len(s)-1):
        small=frame[frame.date<pd.Timestamp(s[t])]
        test=origin.query(small.reset_index(drop=True),rows[small.index],s[[t]])
        assert np.array_equal(test,a[[t]])
    return a,code


def prepare(tag,yr,out,release,stream):
    archive=[]
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    prior=load(762,'1d26d783cec9590eea7a2adee80f2ae12534a07424095db84edbf26d5112f489',
               '3cc358a6a6a736997a617ce7022f63ffb5342561cae7f986f80739707fe861fe')
    support=load(763,'185572a3784d2ae2e3405b3de357b4f9a6baf63c0d0042109e22cca219bba3f4',
                 'cb15ae32681fd5a8c4ccc208f16e7092550f31d85f3cd5518db718f518d36dcc')
    path=ROOT/'early_763/gate.csv'
    assert sha256(path.read_bytes()).hexdigest()=='c693c49ba0169c437f26f0068b3a943f610f810609291fbbe020b096c399c210'
    gate=pd.read_csv(path)
    assert len(gate)==18 and gate.passed.eq(1).all()
    inputs=cache762.load(tag),cache763.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        z1,one=queries(frame,s,inputs[0],queue762,prior,tag,b)
        z2,two=queries(frame,s,inputs[1],queue763,support,tag,b)
        all_features=np.concatenate([z1,z2],axis=2)
        x=all_features[...,[queue763.INDEX[k] for k in queue763.KEYS]]
        previous=r.all_rows(archive)
        info,ready=r.support(previous,start)
        if release:
            model=r.fit(previous,ready)
        stored=[]
        valid=support[(support.branch==tag)&(support.block==str(b))]
        assert len(valid)==18
        for j,h in enumerate(r.H):
            key=dict(branch=tag,block=str(b),h=h)
            base=data[tag,h,str(b)]
            xp=base['XP']
            if release:
                for signal,(stats,methods) in model.items():
                    for i,ticker in enumerate(names):
                        values={}
                        for prefix,(sigma,a0,b0) in zip(['','p','m'],stats):
                            values.update({prefix+'sigma':float(sigma),prefix+'A':float(a0[i,j]),prefix+'B':float(b0[i,j])})
                        out['params'].append(dict(**key,signal=signal,ticker=ticker,**values,
                            **{letter:float(t[i,j]) for letter,t in methods.items()}))
                changes=r.actions(x,model,j)
                forecasts=merge(base,changes)
                hashes={k:pack(stream,v) for k,v in forecasts.items()}
            y,v=p.labels(panel,s,names,h)
            mask=prev.trainmask(names,y,v)
            stored.append((v,mask,y,xp))
            for i,name in enumerate(names):
                d=panel[panel.ticker==name].date.to_numpy('datetime64[D]')
                ix=d.searchsorted(s)
                use=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(use,~np.isnat(v[:,i]))
                assert np.array_equal(d[ix[use]+h],v[use,i])
            for row in valid[valid.h==h].itertuples():
                nz=x[...,queue763.KEYS.index(row.signal)]!=0
                assert ((y>0)&nz).sum(0).min()==row.new_min
                if previous is not None:
                    old=(previous[3][...,queue763.KEYS.index(row.signal)]!=0)&previous[2][...,j]
                    assert old.sum(0).min()==row.old_min
            if release:
                table=dict(ledger=[],groups=[])
                evaluate(names,s,str(b)==str(yr),y,forecasts,p.query(panel,s,names)['t'],hashes,table)
                loss={v['rule']:v['loss'] for v in table['ledger']}
                for k,rows in table.items():
                    out[k].extend(dict(**key,**row) for row in rows)
                for row in r.effects(y,v,xp,changes):
                    assert abs(loss['XP']-loss[row['rule']]-row['gain'])<1.e-11
                    if row['rule'].endswith('J'):
                        k=row['rule'][:2]
                        assert abs(loss[k+'G']-loss[k+'J']-row['benefit']-row['harm'])<1.e-11
                        assert abs(loss[k+'S']-loss[k+'J']-row['route']-row['logpart'])<1.e-11
                    out['effects'].append(dict(**key,**row))
        active=ready and valid.strict.eq(1).all()
        for row in info:
            out['support'].append(dict(branch=tag,block=str(b),**row,train=int(ready),
                                       active=int(active),first=one,second=two))
        if str(b)!=str(yr):
            v,ok,y,xp=[np.stack(cols,-1) for cols in zip(*stored)]
            archive.append((s,v,ok,x,y,xp))
        print(tag,b,flush=True)


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h),b in a.groupby(['branch','h']):
        w=z[(z.branch==branch)&(z.h==h)].pivot(index='key',columns='rule',values='dq')
        for signal in 'XVR':
            x=signal+'_'
            win=support[(support.branch==branch)&(support.h==h)].groupby('block').active.min().astype(bool)
            v=b.pivot(index='block',columns='rule',values='loss')
            rivals=['XP']+[x+k for k in 'PGHNS']
            def advantage(tbl):
                return (tbl[x+'J']+1.e-12<tbl[rivals].min(axis=1))&(tbl[x+'M']+1.e-12<tbl.XP)
            win &= advantage(v)
            for field in ('mae','rmse'):
                v=b.pivot(index='block',columns='rule',values=field)
                win &= v[x+'J']<=v.XP
            count=advantage(w).sum()
            q=win.index.str.contains('Q')
            passed=win[q].sum()*4>=q.sum()*3 and win[~q].item() and count>=9
            yield dict(branch=branch,h=h,signal=signal,wins=win[q].sum(),outer=int(win[~q].item()),
                       names=count,passed=int(passed))


def run(check,release):
    guard(762,check,764)
    signed()
    getcontext().prec=72
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue763.py','tests/gl3v_gibrid/test_queue764b.py'],check=True)
    if release:
        for file in ('support.csv','gate.csv'):
            assert (DIR/file).read_bytes()==(ROOT/'early_764'/file).read_bytes()
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('support','params','effects','ledger','groups')}
    stream=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream)
    stream=stream.getvalue()
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    support=result['support']
    result['gate']=pd.DataFrame(gates(support.drop_duplicates(['branch','block','h'])))
    assert support[support.block.str.startswith('2015Q')].groupby(['block','h'])['first'].nunique().eq(1).all()
    assert support[support.block.str.startswith('2015Q')].groupby(['block','h'])['second'].nunique().eq(1).all()
    assert len(support)==324 and len(result['gate'])==6
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==1404 and a[a.block.str.startswith('2015Q')].groupby(['block','h','rule']).sha256.nunique().eq(1).all()
        result['decision']=pd.DataFrame(decisions(a,result['groups'],support))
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
