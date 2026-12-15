"""K728. Conditional contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue725 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621

DIR=ROOT/'early_725'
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


def branch(tag,yr,panel,data,out,buffer,release):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    xp=np.concatenate([np.stack([data[tag,h,str(b)]['XP'] for h in prev.H],2)
                       for b in blocks(yr)]) if release else None
    raw=g.window(panel,names,days,days,xp)
    ready,stamps,obs=raw
    if release:
        rates,stats,centers=g.price(ready,obs)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        ask=(days>=start)&(days<=end)
        s=days[ask]
        sub=panel[panel.date<=pd.Timestamp(end)]
        for ix in np.flatnonzero(ask)[[0,-1]]:
            prefix=panel[panel.date<pd.Timestamp(days[ix])]
            short=g.window(prefix,names,days[:ix],days[[ix]],xp[:ix] if release else None)
            for original,new in zip(raw,short):
                np.testing.assert_array_equal(original[[ix]],new)
            if release:
                small,_,_=g.price(short[0],short[2])
                for k,v in small.items():
                    np.testing.assert_allclose(rates[k][[ix]],v,rtol=0.,atol=1.e-14)
        out['support'].extend(g.support(tag,b,names,s,ready[ask],stamps[ask]))
        if release:
            for i,name in enumerate(names):
                ok=ask&ready[:,i]
                row=dict(branch=tag,block=str(b),ticker=name,n=ok.sum())
                row.update({k:v[ok,i].mean() if ok.any() else None for k,v in stats.items()})
                row.update({k:((x[ok,i]<0)|(x[ok,i]>2)).sum() for k,x in centers.items()})
                out['params'].append(row)
            side=p.query(sub,s,names)['t']
            for j,h in enumerate(prev.H):
                prices={k:rates[k][ask]*xp[ask,:,j] for k in g.MODELS}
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
            if r in controls or len(set(controls))!=len(controls):
                raise ValueError('controls')
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,release):
    guard(723,check,725)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue725.py'],check=True)
    if release:
        prior_gate=pd.read_csv(DIR/'gate.csv')
        if len(prior_gate)!=2 or not prior_gate.passed.eq(1).all():
            raise ValueError('gate')
    buffer=io.BytesIO()
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,prev.source(f'{yr}-12-31'),data,out,buffer,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    gate=[]
    for tag,a in result['support'].groupby('branch'):
        m=a.groupby('block')[['ready','origins','targets']].min()
        active=(m.ready>=1)&(m.origins>=34)&(m.targets>=22)
        interior=active.index.str.contains('Q')
        n=interior.sum()
        wins=active[interior].sum()
        outer=int(active[~interior].item())
        gate.append(dict(branch=tag,n=n,wins=wins,outer=outer,
                         passed=int(outer and wins*4>=n*3)))
    result['gate']=pd.DataFrame(gate)
    if len(result['support'])!=306 or len(result['gate'])!=2:
        raise ValueError('size')
    print(result['gate'])
    DIR.mkdir(exist_ok=True)
    files={}
    if release:
        if not result['gate'].passed.all():
            raise ValueError('support')
        result['decision']=decision(result)
        ledger=result['ledger']
        if len(ledger)!=1026:
            raise ValueError('count')
        ref=pd.read_csv(prev.ROOT/'early_686/ledger.csv',float_precision='round_trip',dtype={'block':str})
        pd.testing.assert_frame_equal(ref[ref.rule.isin(g.PARENTS)].reset_index(drop=True),
            ledger[ledger.rule.isin(g.PARENTS)].reset_index(drop=True),check_exact=True)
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
