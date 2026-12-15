"""K725. Conditional contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue722 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621, queue721

DIR=ROOT/'early_722'
PRE=('support','gate')


def outputs():
    return {k:[] for k in ['support','params','ledger','groups','counts','gains','decomposition']}


def scores(key,year,names,days,sub,side,h,base,prices,buffer,out):
    y,tp=p.labels(sub,days,names,h)
    forecasts={**base,**prices}
    stats=dict(ledger=[],groups=[],counts=[])
    for k,price in prices.items():
        for j,name in enumerate(names):
            old=base['XP'][:,j]
            change=abs(price[:,j]-old)>1.e-14+1.e-10*old
            stats['counts'].append(dict(rule=k,ticker=name,different=change.sum(),observed=len(old)))
    hashes={r:pack(buffer,m) for r,m in forecasts.items()}
    evaluate(names,days,year,y,forecasts,side,hashes,stats)
    stats['gains']=[dict(parent=b,**row) for a,b in g.PAIRS
                    for row in f.gains(days,tp,y,forecasts,[(a,b)])]
    stats['decomposition']=list(g.split(y,forecasts))
    loss={r['rule']:r['loss'] for r in stats['ledger']}
    for r in stats['gains']+stats['decomposition']:
        np.testing.assert_allclose(loss[r.get('parent','XP')]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
    for k,items in stats.items():
        out[k].extend(dict(**key,h=h,**item) for item in items)


def setup(panel,names,past,start,release):
    return prev.calendar(panel[panel.date<pd.Timestamp(start)],names,past,start,release)


def signals(panel,names,days,xp):
    centers=queue721.centers(panel,names,days)
    chunks=[]
    for i in range(0,len(days),64):
        n=min(64,len(days)-i)
        # Keep identical SIMD tails on prefixes. Padding carries no observations.
        f=np.ones((64,17,3))
        b=np.zeros((64,17,2))
        f[:n]=xp[i:i+n]
        b[:n]=centers[i:i+n]
        chunks.append(queue721.shape(f,b)[1][:n])
    return np.concatenate(chunks)


def branch(tag,yr,panel,data,out,buffer,release):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    xp=np.concatenate([np.stack([data[tag,h,str(b)]['XP'] for h in prev.H],2)
                       for b in blocks(yr)])
    flags=signals(panel,names,days,xp)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        before=days<start
        ask=(~before)&(days<=end)
        s=days[ask]
        sub=panel[panel.date<=pd.Timestamp(end)]
        v,y=setup(panel,names,days[before],start,release)
        current=flags[ask]
        snapshots=[]
        for t in (s[0],s[-1]):
            short=sub[sub.date<pd.Timestamp(t)]
            available=days<=t
            sliced=signals(short,names,days[available],xp[available])
            np.testing.assert_array_equal(sliced[:-1][:before.sum()],flags[before])
            snapshots.append(sliced[-1])
            for original,new in zip((v,y),setup(short,names,days[before],start,release)):
                if original is not None:
                    np.testing.assert_array_equal(original,new)
        check=np.stack(snapshots)
        np.testing.assert_array_equal(check,current[[0,-1]])
        values={}
        for ch in g.CHANNELS:
            key=dict(branch=tag,block=str(b),channel=ch)
            info=list(g.support(key,names,v,flags[before],current))
            out['support'].extend(info)
            if release:
                params,coefs=g.fit(key,names,flags[before],y,xp[before],v,info[0]['active'])
                out['params'].extend(params)
                small=dict(g.predict(check,xp[ask][[0,-1]],coefs))
                for part,price in g.predict(current,xp[ask],coefs):
                    np.testing.assert_array_equal(price[[0,-1]],small[part])
                    values[ch+part]=price
        if release:
            side=p.query(sub,s,names)['t']
            for j,h in enumerate(prev.H):
                prices={k:values[k][:,:,j] for k in g.MODELS}
                scores(dict(branch=tag,block=str(b)),str(b)==str(yr),names,s,sub,side,h,
                       data[tag,h,str(b)],prices,buffer,out)


def decision(results):
    ix = ['branch','block','h']
    v = results['ledger'].pivot(index=ix,columns='rule',values='loss')
    groups = results['groups'].query("axis=='ticker'")
    rows = []
    for (branch,h),a in v.groupby(level=['branch','h']):
        outer = '2016' if branch=='full' else '2018'
        q = a.index.get_level_values('block')!=outer
        tick = groups[groups.branch.eq(branch)&groups.h.eq(h)].pivot(index='key',columns='rule',values='dq')
        for s in g.CHANNELS:
            controls = g.controls(s)
            r = g.CHANNELS[s]
            if r in controls or len(set(controls))!=10:
                raise ValueError('controls')
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,release):
    guard(720,check,722)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue722.py'],check=True)
    lock=dict(panel='b6ef727c32d1020f159734d3c811e02f981b39826842391621d53e721bd8508b',
              stats='1aa6ddbcbb7733b91587726b968b9fc860958b5c5bdf78dc4285610350b102d1',
              summary='435cdc0d4fdd1dd81e47045be4ae4b406c73c73bfad7c38a3c45ce5f04b474d9',
              gate='180ef9e3767192478b71313762a42ae637c7d7ae37a9bbf4091d9a1a5e1623c3')
    parent=ROOT/'early_721'
    for k,want in lock.items():
        if sha256((parent/(k+('.csv.gz' if k=='panel' else '.csv'))).read_bytes()).hexdigest()!=want:
            raise ValueError(k)
    passed=pd.read_csv(parent/'gate.csv').passed
    if len(passed)!=6 or not passed.eq(1).all():
        raise ValueError('parent')
    if release:
        prior_gate=pd.read_csv(DIR/'gate.csv')
        if len(prior_gate)!=6 or not prior_gate.passed.eq(1).all():
            raise ValueError('gate')
    buffer=io.BytesIO()
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,prev.source(f'{yr}-12-31'),data,out,buffer,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    gate=[]
    for (tag,k),a in result['support'].groupby(['branch','channel']):
        active=a.groupby('block').active.min()
        interior=active.index.str.contains('Q')
        n=interior.sum()
        wins=active[interior].sum()
        outer=active[~interior].item()
        gate.append(dict(branch=tag,signal=k,n=n,wins=wins,outer=outer,
                         passed=int(outer and wins*4>=n*3)))
    result['gate']=pd.DataFrame(gate)
    if len(result['support'])!=918 or len(result['gate'])!=6:
        raise ValueError('size')
    print(result['gate'])
    DIR.mkdir(exist_ok=True)
    files={}
    if release:
        if not result['gate'].passed.all():
            raise ValueError('support')
        result['decision']=decision(result)
        ledger=result['ledger']
        if len(ledger)!=1242:
            raise ValueError('count')
        ref=pd.read_csv(prev.ROOT/'early_686/ledger.csv',float_precision='round_trip',dtype={'block':str})
        pd.testing.assert_frame_equal(ref[ref.rule.isin(g.PARENTS)].reset_index(drop=True),
            ledger[ledger.rule.isin(g.PARENTS)].reset_index(drop=True),check_exact=True)
        for _,rows in ledger[ledger.block=='2015Q1'].groupby(['branch','h']):
            assert rows[rows.rule.isin(['XP',*g.MODELS])].sha256.nunique()==1
        twin=ledger[ledger.block.str.startswith('2015Q')]
        assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
        packet=buffer.getvalue()
        validate(packet,ledger)
        files['storage.txt']=f'<f8 C {len(packet)} {sha256(packet).hexdigest()}\n'.encode()
        print(result['decision'])
    files.update({k+'.csv':v.to_csv(index=False).encode() for k,v in result.items()})
    for name,payload in files.items():
        path=DIR/name
        if check or release and name.split('.')[0] in PRE:
            if path.read_bytes()!=payload:
                raise ValueError(name)
        else:
            with path.open('xb') as f0:
                f0.write(payload)
        print(name,len(payload),sha256(payload).hexdigest())
    if release:
        return packet


if __name__=='__main__':
    if '--stream' in sys.argv:
        import os
        if not {'--release','--check'}<=set(sys.argv):
            raise ValueError('requires --check --release')
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run(True,True))
    else:
        run('--check' in sys.argv,'--release' in sys.argv)
