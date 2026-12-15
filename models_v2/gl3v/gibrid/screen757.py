"""K760. Check all origins, feedback delays, calendar and anchor hashes."""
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
from . import pair591 as p,queue744 as c,queue757 as r,cache621

DIR=ROOT/'early_757'


def prepare(tag,yr,out,release,stream):
    archive={h:[] for h in c.H}
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        hist=[(*r.daily(panel[panel.ticker==i]),i=='IRAO') for i in names]
        for h in c.H:
            key=dict(branch=tag,block=str(b),h=h)
            base=data[tag,h,str(b)]
            xp=base['XP']
            raw=np.stack([r.history(d,x,s,h,ir) for d,x,ir in hist],axis=1)
            for t in (0,len(s)-1):
                prefix=np.stack([r.history(d[d<s[t]],x[d<s[t]],s[[t]],h,ir) for d,x,ir in hist],axis=1)
                assert np.array_equal(raw[[t]],prefix)
            sha=sha256(raw.tobytes()).hexdigest()
            ok=raw[:,:,0,0]>0
            stats,statsf=r.stats(archive[h],start)
            z=r.inputs(raw,xp) if release else None
            if release:
                theta=r.fit(archive[h],start)
                out['params'].append(dict(**key,**dict(zip(r.KEYS,map(float,theta)))))
                changes,inc=r.actions(z,theta)
                forecasts={**base,**{k:xp/(1+v) for k,v in changes.items()}}
                hashes={k:pack(stream,v) for k,v in forecasts.items()}
            y,v=p.labels(panel,s,names,h)
            for j,(d,_,_) in enumerate(hist):
                ix=d.searchsorted(s)
                valid=(ix+h<len(d))&(s==d[ix.clip(max=len(d)-1)])
                assert np.array_equal(valid,~np.isnat(v[:,j]))
                assert np.array_equal(d[ix[valid]+h],v[valid,j])
            n=(y>0).sum(0).min()
            m=((y>0)&ok).sum(0).min()
            active=statsf['fdays']>=22 and statsf['fnames']==17 and m>0
            out['support'].append(dict(**key,**stats,personal=n,active=int(active),sha256=sha,**statsf,fpersonal=m))
            if release:
                table=dict(ledger=[],groups=[])
                evaluate(names,s,str(b)==str(yr),y,forecasts,p.query(panel,s,names)['t'],hashes,table)
                loss={v['rule']:v['loss'] for v in table['ledger']}
                for k,rows in table.items():
                    out[k].extend(dict(**key,**row) for row in rows)
                for row in r.effects(y,v,xp,changes,inc):
                    assert abs(loss['XP']-loss[row['rule']]-row['gain'])<1.e-11
                    assert abs(loss['L']-loss[row['rule']]-row['benefit']-row['harm'])<1.e-11
                    out['effects'].append(dict(**key,**row))
            if str(b)!=str(yr):
                mask=r.trainmask(names,y,v)
                day,i=np.where(mask)
                archive[h].append((s[day],v[mask],i,y[mask],xp[mask],z[mask] if release else ok[mask],ok[mask]))
        print(tag,b,flush=True)


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h),b in a.groupby(['branch','h']):
        w=z[(z.branch==branch)&(z.h==h)].pivot(index='key',columns='rule',values='dq')
        for x in 'ZCR':
            win=support[(support.branch==branch)&(support.h==h)].set_index('block').active.astype(bool)
            v=b.pivot(index='block',columns='rule',values='loss')
            rivals=['XP','L',x+'5']+(['Z0'] if x!='Z' else [])
            win &= v[x+'0']+1.e-12<v[rivals].min(axis=1)
            for field in ('mae','rmse'):
                v=b.pivot(index='block',columns='rule',values=field)
                win &= v[x+'0']<=v.XP
            count=(w[x+'0']+1.e-12<w[rivals].min(axis=1)).sum()
            q=win.index.str.contains('Q')
            passed=win[q].sum()*4>=q.sum()*3 and win[~q].item() and count>=9
            yield dict(branch=branch,h=h,signal=x,wins=win[q].sum(),outer=int(win[~q].item()),
                       names=count,passed=int(passed))


def run(check,release):
    guard(756,check,757)
    getcontext().prec=100
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue746.py','tests/gl3v_gibrid/test_queue757.py'],check=True)
    if release:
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
    result['gate']=pd.DataFrame(gates(support))
    assert support[support.block.str.startswith('2015Q')].groupby(['block','h']).sha256.nunique().eq(1).all()
    assert len(support)==54 and len(result['gate'])==6
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==648 and a[a.block.str.startswith('2015Q')].groupby(['block','h','rule']).sha256.nunique().eq(1).all()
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
