"""K755. Reproduce the signed K754 forecasts before scoring any crossed controls."""
import sys
import io
import os
import subprocess
from hashlib import sha256
import pandas as pd
import numpy as np
from .screen591 import ROOT,guard
from .screen686 import pack
from .screen614 import evaluate
from .screen750 import panels,digest
from . import pair591 as p,queue743 as r,queue750 as z,queue752 as f,cache621

DIR=ROOT/'early_752'


def frozen(dirname,filename,sha,index):
    file=ROOT/dirname/filename
    assert sha256(file.read_bytes()).hexdigest()==sha
    return pd.read_csv(file,usecols=index+['sha256']).set_index(index,verify_integrity=True).sha256.to_dict()


def inputs():
    keys=['branch','block','h','base']
    signs=frozen('early_750','signatures.csv','69e1e1f1e422ffb8b721cdeeb31c1742d861cfaec3d7e704b6cf636224c04fa9',keys)
    prior=frozen('early_743','ledger.csv','331bebce73874a56c75eb9f97a0b05d7396030aff2a4b256a49f2423a6de1a05',keys+['rule'])
    assert len(signs)==108 and len(prior)==756
    return signs,prior


def prepare(tag,yr,out,release,stream,signs,prior,proof,old,daily):
    data,_=cache621.load(tag)
    for key,start,names,s,raw,market,tape,archive,panel in panels(tag,yr):
        block=key['block']
        if block=='2014':
            continue
        slow=r.history(archive,22,start)
        for h in (1,5,22):
            k=dict(**key,h=h)
            past=r.history(archive,h,start)
            parents=data[tag,h,block]
            xp=parents['XP']
            assert list(parents)==list(cache621.PARENTS)
            forecasts=dict(parents)
            rows=[]
            for base in 'RO':
                idx=(tag,block,h,base)
                matrix=z.classify(past,base,raw,tape,start)
                assert digest(matrix)==signs[idx]
                keep=z.eligible(matrix)
                count=keep.sum(0).min()
                diff=((matrix[...,5:8]>0)&keep[...,None]).sum((0,1))
                rows.append(dict(**k,base=base,minimum=count,**dict(zip(('AD','AM','DM'),diff))))
                probs={}
                for rule,pair,_,_ in r.issue(past,slow,base,raw):
                    rawbytes=pair.astype('<f8').tobytes()
                    proof.update(rawbytes)
                    assert sha256(rawbytes).hexdigest()==prior[idx+(rule,)]
                    probs[rule]=pair[:,:,1]
                extra,stats=f.issue(past,base,raw,tape,start,keep,probs,xp)
                out['cross'].append(dict(**k,base=base,**stats))
                if stats['refused']:
                    raise ValueError('mask')
                forecasts.update(extra)
            for name,val in forecasts.items():
                if name in parents or (len(name)==4 and name[-1] in 'CADM'):
                    assert sha256(val.astype('<f8').tobytes()).hexdigest()==old.pop((tag,block,h,name))
            if release:
                hashes={u:pack(stream,a) for u,a in forecasts.items()}
            y,v=p.labels(panel,s,names,h)
            n=(y>0).sum(0).min()
            for row in rows:
                active=int(min(n,row['minimum'],row['AD'],row['AM'],row['DM'])>0)
                out['support'].append(dict(**row,personal=n,active=active))
            if release:
                table=dict(ledger=[],groups=[])
                evaluate(names,s,block==str(yr),y,forecasts,p.query(panel,s,names)['t'],hashes,table)
                loss={v['rule']:v['loss'] for v in table['ledger']}
                for field,items in table.items():
                    out[field].extend(dict(**k,**row) for row in items)
                for row in f.evaluate_days(y,v,forecasts,loss,daily):
                    out['effects'].append(dict(**k,**row))
                for base in 'RO':
                    for sig in r.RULES[1:]:
                        c,n,t=f.decomposition(loss,base+sig)
                        assert abs(c+n+t-(loss[base+sig+'B']-loss[base+sig+'M']))<1.e-11
                        out['interaction'].append(dict(**k,base=base,signal=sig,composition=c,value=n,interaction=t))


def gates(data):
    for (branch,h,base),a in data.groupby(['branch','h','base']):
        q=a.block.str.contains('Q')
        wins=a[q].active.sum()
        outer=a[~q].active.item()
        yield dict(branch=branch,h=h,base=base,wins=wins,outer=outer,passed=int(outer and wins*4>=q.sum()*3))


def decisions(a,groups,support):
    z=groups[groups.axis=='ticker']
    for (branch,h),b in a.groupby(['branch','h']):
        w=z[(z.branch==branch)&(z.h==h)].pivot(index='key',columns='rule',values='dq')
        active=support[(support.branch==branch)&(support.h==h)].groupby('block').active.min().astype(bool)
        q=active.index.str.contains('Q')
        L,R,E=[b.pivot(index='block',columns='rule',values=k) for k in ('loss','rmse','mae')]
        for sig in r.RULES[1:]:
            for law in 'ADM':
                win=active.copy()
                ok=np.ones(len(w),bool)
                for base in 'RO':
                    x=base+sig+law
                    controls=['XP',base+sig+'C',base+sig+'B']
                    if law=='M':
                        controls.extend([base+sig+'G',base+sig+'V'])
                    win &= (L[x]+1.e-12<L[controls].min(axis=1))&(R[x]<=R.XP)&(E[x]<=E.XP)
                    ok &= (w[x]+1.e-12<w[controls].min(axis=1)).to_numpy()
                passed=win[q].sum()*4>=q.sum()*3 and win[~q].item() and ok.sum()>=9
                yield dict(branch=branch,h=h,signal=sig,law=law,wins=win[q].sum(),outer=int(win[~q].item()),
                           names=ok.sum(),passed=int(passed))


def run(check,release):
    guard(750,check,752)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue750.py',
                    'tests/gl3v_gibrid/test_queue751.py','tests/gl3v_gibrid/test_queue752.py'],check=True)
    if release:
        gate=pd.read_csv(DIR/'gate.csv')
        if len(gate)!=12 or not gate.passed.eq(1).all():
            raise ValueError('gate')
    out={k:[] for k in ('support','cross','interaction','effects','ledger','groups')}
    signs,prior=inputs()
    proof=sha256()
    old=frozen('early_751','ledger.csv','fadb39d9577ad10a3ef81a7de4f0b7c9d5b959f87b7c6386509739973c1f7f19',
               ['branch','block','h','rule'])
    assert len(old)==2862
    daily=io.BytesIO()
    stream=io.BytesIO()
    for tag,yr in cache621.ENDS.items():
        prepare(tag,yr,out,release,stream,signs,prior,proof,old,daily)
    assert not old
    assert proof.hexdigest()=='e8684a4978dbc04b02a1f80c31035957be35899eceb1a8ed753bf6d73d4cfa33'
    stream=stream.getvalue()
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    support=result['support']
    result['gate']=pd.DataFrame(gates(support))
    assert len(support)==108 and len(result['gate'])==12
    files={}
    if release:
        assert result['gate'].passed.eq(1).all()
        a=result['ledger']
        assert len(a)==5022 and a[a.block.str.startswith('2015Q')].groupby(['block','h','rule']).sha256.nunique().eq(1).all()
        assert len(result['interaction'])==648 and len(result['effects'])==4752
        result['decision']=pd.DataFrame(decisions(a,result['groups'],support))
        assert len(result['decision'])==108
        daily=daily.getvalue()
        files['storage.txt']=''.join(f'<f8 C {len(u)} {sha256(u).hexdigest()}\n' for u in (stream,daily)).encode()
    files.update({k+'.csv':a.to_csv(index=False).encode() for k,a in result.items()})
    DIR.mkdir(exist_ok=True)
    for k,data in files.items():
        path=DIR/k
        if check or release and k in ('support.csv','gate.csv','cross.csv'):
            assert path.read_bytes()==data
        else:
            with path.open('xb') as f:
                f.write(data)
        print(k,len(data),sha256(data).hexdigest())
    return stream,daily


if __name__=='__main__':
    if '--stream' in sys.argv:
        assert {'--release','--check'}<=set(sys.argv)
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            data,daily=run(True,True)
            out.write(data)
            if '--both' in sys.argv:
                out.write(daily)
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
