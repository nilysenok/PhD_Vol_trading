"""K731. Conditional contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue728 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621

DIR=ROOT/'early_728'
PRE=('support','gate')


def outputs():
    return {k:[] for k in ['support','params','ledger','groups','counts','gains','decomposition','dates']}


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
    stats['dates']=[]
    ok=y>0
    dates,indices=np.unique(tp[ok],return_inverse=True)
    for k in g.CHANNELS.values():
        old,new=base['XP'],prices[k]
        gain=y*(1/old-1/new)+np.log(old/new)
        v=np.bincount(indices,weights=(gain/(len(names)*ok.sum(0)))[ok])
        if abs(v.sum()-(loss['XP']-loss[k]))>=1.e-11:
            raise ValueError('dates')
        stats['dates'].append(dict(rule=k,n=len(v),win=(v>0).sum(),best=str(dates[v.argmax()]),
            maximum=v.max(),worst=str(dates[v.argmin()]),minimum=v.min(),without=v.sum()-v.min(),
            changes=(v.sum()*(v.sum()-v)<0).sum()))
    for k,items in stats.items():
        out[k].extend(dict(**key,h=h,**item) for item in items)


def prepare(tag,yr,panel,data,out,release):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    path=ROOT/'early_592'/'params.csv'
    if sha256(path.read_bytes()).hexdigest()!='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a':
        raise ValueError('params')
    params=pd.read_csv(path,float_precision='round_trip',dtype={'block':str})
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        sub=panel[panel.date<=pd.Timestamp(end)]
        par=params[params.branch.eq(tag)&params.block.eq(str(b))]
        raw=g.replay(sub,names,start,s,par)
        for ix in [0,len(s)-1]:
            prefix=sub[sub.date<pd.Timestamp(s[ix])]
            short=g.replay(prefix,names,start,s[[ix]],par)
            for i,(new,original) in enumerate(zip(short,raw)):
                expected=original[:,[ix]] if i==0 else original if i<=2 else original[[ix]]
                np.testing.assert_array_equal(new,expected)
        key=dict(branch=tag,block=str(b))
        for h in prev.H:
            base=data[tag,h,str(b)]
            features=g.features(raw,h,base)
            d,active,valid,r,V,C=features
            pool=len(np.unique(d[active]))
            for i,name in enumerate(names):
                ok=active[:,i]
                c=C[ok,i]
                out['support'].append(dict(**key,h=h,ticker=name,requests=len(s),active=len(c),
                    dates=len(np.unique(d[ok,i])),pool=pool,minimum=c.min() if len(c) else None,
                    maximum=c.max() if len(c) else None))
            if release:
                prices,rates,prob=g.prices(raw,features,h,base['XP'])
                for i,name in enumerate(names):
                    ok=active[:,i]
                    row=dict(**key,h=h,ticker=name,n=ok.sum())
                    if ok.any():
                        a=prob[ok,i]
                        row.update(C=C[ok,i].mean(),V=V[ok,i].mean(),res=(r-.5*V)[ok,i].mean(),
                                   post=a.mean(),peak=a.max(),major=(a>.5).sum())
                        for k in g.CHANNELS.values():
                            x=abs(rates[k][ok,i])
                            row[k]=x.mean()
                            row[k+'max']=x.max()
                        for k in ('M','P'):
                            row[k+'diff']=abs(rates[k+'1'][ok,i]-rates[k+'2'][ok,i]).mean()
                    out['params'].append(row)
                yield key,str(b)==str(yr),names,s,sub,p.query(sub,s,names)['t'],h,base,prices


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
    guard(726,check,728)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue728.py'],check=True)
    if release:
        prior_gate=pd.read_csv(DIR/'gate.csv')
        if len(prior_gate)!=6 or not prior_gate.passed.eq(1).all():
            raise ValueError('gate')
    buffer=io.BytesIO()
    out=outputs()
    prepared=[]
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        prepared.extend(prepare(tag,yr,prev.source(f'{yr}-12-31'),data,out,release))
    for packet0 in prepared:
        scores(*packet0,buffer,out)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    gate=[]
    for (tag,h),a in result['support'].groupby(['branch','h']):
        m=a.groupby('block')[['dates','pool']].min()
        active=(m.dates>=2)&(m.pool>=22)
        interior=active.index.str.contains('Q')
        n=interior.sum()
        wins=active[interior].sum()
        outer=int(active[~interior].item())
        gate.append(dict(branch=tag,h=h,n=n,wins=wins,outer=outer,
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
        if len(ledger)!=756:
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
