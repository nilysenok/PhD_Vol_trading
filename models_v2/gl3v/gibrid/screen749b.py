"""K752B. Check all origins, feedback delays, calendar and anchor hashes."""
import sys
from decimal import localcontext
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
from . import pair591 as p,queue747 as c,queue749 as r,queue749b as hp,cache621

DIR=ROOT/'early_749b'


def prepare(tag,yr,out,release,stream):
    history={h:[hp.Moments() for _ in range(3)] for h in (1,5,22)}
    frame=source(f'{yr}-12-31')
    names=sorted(frame.ticker.unique())
    axis=np.unique(frame.date.to_numpy('datetime64[D]'))
    data,_=cache621.load(tag)
    path=ROOT/'early_747'/'geometry.csv'
    if sha256(path.read_bytes()).hexdigest()!='d53c67bd9d4bc0e91024f6669ebccaa6fea896b17f775d57a4f0806ad32f8be9':
        raise ValueError('geometry')
    old=pd.read_csv(path).groupby(['branch','block','h']).weak.min()
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        panel=frame[frame.date<=pd.Timestamp(end)]
        for h,state in history.items():
            key=dict(branch=tag,block=str(b),h=h)
            base=data[tag,h,str(b)]
            xp=base['XP']
            weak=old[tag,str(b),h]
            states=[o.prepare(start) for o in state]
            ready=weak and all(u[1] for u in states)
            if str(b)!=str(yr) or release:
                arrays=list(hp.designs(xp,base['B']))
            if release:
                actions={}
                forecasts=dict(base)
                for letter,a,info,o in zip(c.MARKS,arrays,states,state):
                    beta,count,bs,prices=o.issue(a,info,ready,xp)
                    out['params'].append(dict(**key,signal=letter,**count,**dict(zip(names,beta))))
                    for k,u,price in zip('ISON',bs,prices):
                        actions[letter+k]=u
                        forecasts[letter+k]=price
                hashes={k:pack(stream,v) for k,v in forecasts.items()}
            y,v=p.labels(panel,s,names,h)
            n=(y>0).sum(0).min()
            for letter,info in zip(c.MARKS,states):
                out['support'].append(dict(**key,signal=letter,**info[0],weak=weak,personal=n,active=int(ready and n>0)))
            if release:
                table=dict(ledger=[],groups=[])
                evaluate(names,s,str(b)==str(yr),y,forecasts,p.query(panel,s,names)['t'],hashes,table)
                loss={v['rule']:v['loss'] for v in table['ledger']}
                for k,rows in table.items():
                    out[k].extend(dict(**key,**row) for row in rows)
                for row in r.effects(y,v,xp,actions):
                    assert abs(loss['XP']-loss[row['rule']]-row['gain'])<1.e-11
                    out['effects'].append(dict(**key,**row))
            if str(b)!=str(yr):
                mask=c.trainmask(names,y,v)
                for o,a in zip(state,arrays):
                    o.append(a,s,v,mask,end,xp,y if release else None)
        print(tag,b,flush=True)


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h),b in a.groupby(['branch','h']):
        w=z[(z.branch==branch)&(z.h==h)].pivot(index='key',columns='rule',values='dq')
        for x in 'MVH':
            win=support[(support.branch==branch)&(support.h==h)].set_index('block').active.astype(bool)
            v=b.pivot(index='block',columns='rule',values='loss')
            win &= v[x+'I']+1.e-12<v[['XP',x+'S',x+'O',x+'N']].min(axis=1)
            for field in ('mae','rmse'):
                v=b.pivot(index='block',columns='rule',values=field)
                win &= v[x+'I']<=v.XP
            count=(w[x+'I']+1.e-12<w[['XP',x+'S']].min(axis=1)).sum()
            q=win.index.str.contains('Q')
            passed=win[q].sum()*4>=q.sum()*3 and win[~q].item() and count>=9
            yield dict(branch=branch,h=h,signal=x,wins=win[q].sum(),outer=int(win[~q].item()),
                       names=count,passed=int(passed))


def run(check,release):
    with localcontext() as ctx:
        ctx.prec=52
        return run_hp(check,release)


def run_hp(check,release):
    card=ROOT/'kartochki'/'K752B_krug749.md'
    if sha256(card.read_bytes()).hexdigest()!='3f0cdd92ffcfce47ad42dbec4c127a501877d958aa754dd4f3518ad1025ebd3c':
        raise ValueError('card')
    guard(747,check,749)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue747.py','tests/gl3v_gibrid/test_queue749.py','tests/gl3v_gibrid/test_queue749b.py'],check=True)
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
    support=result['support'].query("signal=='M'")
    result['gate']=pd.DataFrame(gates(support))
    assert len(support)==54 and len(result['gate'])==6
    for name in ['support','gate']:
        ref=pd.read_csv(ROOT/'early_749'/(name+'.csv'))
        pd.testing.assert_frame_equal(ref,result[name],check_exact=False,atol=1.e-16,rtol=1.e-9,check_dtype=False)
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==918 and a[a.block.str.startswith('2015Q')].groupby(['block','h','rule']).sha256.nunique().eq(1).all()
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
