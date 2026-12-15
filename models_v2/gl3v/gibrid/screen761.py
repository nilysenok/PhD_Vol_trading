"""K764. Two auxiliary squared outcomes with explicit label delays."""
import sys
import io
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard,source
from .screen686 import blocks
from .screen744 import gates
from . import pair591 as p,queue744 as c,queue761 as r,cache621,cache759,queue742 as g,queue759 as u
from . import queue746 as prev

DIR=ROOT/'early_761'


def prepare(tag,yr,out,release,stream):
    archive={h:[] for h in c.H}
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    path=ROOT/'early_759'/'support.csv'
    if sha256(path.read_bytes()).hexdigest()!='61b736f3ae4e0997962540e9636e8bdc59852cc651066b6fe3c9b393b6a944d5':
        raise ValueError('input')
    cached=cache759.load(tag,pd.read_csv(path))
    controls=pd.read_csv(path.with_name('gate.csv'))
    assert len(controls)==6 and controls[['passed','fpassed']].eq(1).all().all()
    old=pd.read_csv(path).set_index(['branch','block','h'])
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        hist=[(*g.daily(panel[panel.ticker==i]),i=='IRAO') for i in names]
        raw=np.stack([u.window(d,x,s,ir) for d,x,ir in hist],axis=1)
        for t in (0,len(s)-1):
            prefix=np.stack([u.window(d[d<s[t]],x[d<s[t]],s[[t]],ir) for d,x,ir in hist],axis=1)
            assert np.array_equal(raw[[t]],prefix)
        digest=sha256(raw.tobytes()).hexdigest()
        for h in c.H:
            key=dict(branch=tag,block=str(b),h=h)
            base=data[tag,h,str(b)]
            assert base['XP'].shape==raw.shape[:2]
            grid=cached[str(b),h]
            sha=sha256(grid.tobytes()).hexdigest()
            both=old.loc[(tag,str(b),h)]
            assert both.raw==digest and both.sha256==sha
            k=grid[...,2]-grid[...,3]
            info=r.prepare(hist,s,h,raw)
            ok,minimum,product,_,mass,_=info
            for t in (0,len(s)-1):
                prefix=[(d[d<s[t]],x[d<s[t]],ir) for d,x,ir in hist]
                test=r.prepare(prefix,s[[t]],h,raw[[t]])
                for j in [0,2,3,4,5]:
                    np.testing.assert_array_equal(info[j][[t]],test[j])
            meta=prev.support(archive[h],start)
            if release:
                pred=r.predict(info,k,h)
                payload=pred.tobytes()
                signature=sha256(payload).hexdigest()
                stream.write(payload)
            y,v=p.labels(panel,s,names,h)
            for j,(d,_,_) in enumerate(hist):
                ix=d.searchsorted(s)
                valid=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(valid,~np.isnat(v[:,j]))
                assert np.array_equal(d[ix[valid]+h],v[valid,j])
            n=((y>0)&ok).sum(0).min()
            active=meta['days']>=22 and meta['names']==17 and n>0
            out['support'].append(dict(**key,**meta,personal=n,active=int(active),raw=digest,
                sha256=sha,ready=ok.sum(),minimum=minimum,negative=(ok&(product<0)).sum()))
            if release:
                facts,missing=r.realised(hist,s,h,k,mass,y>0,v)
                out['stamps'].append(dict(**key,sha256=signature,fact=sha256(facts.tobytes()).hexdigest(),missing=missing))
                keys=dict(ticker=np.asarray(names),month=s.astype('datetime64[M]').astype(str)[:,None],
                          t=p.query(panel,s,names)['t'])
                for j,name in enumerate(r.TARGETS):
                    r.parts(out['ledger'],out['groups'],dict(**key,target=name),str(b)==str(yr),
                            facts[...,j],v,pred[...,j,:],keys)
            if str(b)!=str(yr):
                mask=prev.trainmask(names,y,v)&ok
                day,i=np.where(mask)
                archive[h].append((s[day],v[mask],i))
        print(tag,b,flush=True)


def decisions(ledger,groups,support):
    for (branch,h),a in ledger.groupby(['branch','h']):
        status=support[(support.branch==branch)&(support.h==h)].set_index('block').active.astype(bool)
        t=groups[(groups.branch==branch)&(groups.h==h)&(groups.axis=='ticker')]
        for x,rivals in [('I','ZR'),('C','ZIRD'),('D','ZIR')]:
            wins=status.copy()
            names=pd.Series(True,index=sorted(t.key.unique()))
            for target in r.TARGETS:
                scores=a[a.target==target].pivot(index='block',columns='rule',values='mse')
                d=t[t.target==target].pivot(index='key',columns='rule',values='mse')
                wins &= scores[x]+1.e-12<scores[list(rivals)].min(axis=1)
                names &= d[x]+1.e-12<d[list(rivals)].min(axis=1)
            q=wins.index.str.contains('Q')
            passed=wins[q].sum()*4>=q.sum()*3 and wins[~q].item() and names.sum()>=9
            control=(x=='D' and h==1)
            assert not control or not wins.any()
            yield dict(branch=branch,h=h,rule=x,wins=wins[q].sum(),outer=int(wins[~q].item()),
                       names=names.sum(),control=int(control),passed=int(passed))


def run(check,release):
    guard(759,check,761)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue759.py','tests/gl3v_gibrid/test_queue761.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=6 or not gate.passed.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('support','stamps','ledger','groups')}
    stream=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream)
    stream=stream.getvalue()
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    support=result['support']
    result['gate']=pd.DataFrame(gates(support))
    assert support[support.block.str.startswith('2015Q')].groupby(['block','h']).sha256.nunique().eq(1).all()
    assert support[support.block.str.startswith('2015Q')].groupby(['block','h']).raw.nunique().eq(1).all()
    assert len(support)==54 and len(result['gate'])==6
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==540
        for frame in result.values():
            if 'block' in frame:
                rows=frame[frame.block.str.startswith('2015Q')].drop(columns='branch')
                assert len(rows.drop_duplicates())*2==len(rows)
        result['decision']=pd.DataFrame(decisions(a,result['groups'],support))
        files['storage.txt']=f'<i8 C {len(stream)} {sha256(stream).hexdigest()}\n'.encode()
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
            assert (DIR/'storage.txt').read_text()==f'<i8 C {len(data)} {sha256(data).hexdigest()}\n'
            out.write(data)
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
