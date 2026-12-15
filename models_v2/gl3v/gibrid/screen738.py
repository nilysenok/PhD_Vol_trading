"""K741. Conditional contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue738 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621,screen618

DIR=ROOT/'early_738'
PRE=('support','coverage','masks','gate')


def outputs():
    return {k:[] for k in ['support','coverage','masks','params','ledger','groups','counts','gains','decomposition','dates']}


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
    if [row['signal'] for row in stats['decomposition']]!=list(g.CHANNELS.values()):
        raise ValueError('decomposition keys')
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


def prepare(tag,yr,data,out,release):
    panel=prev.source(f'{yr}-12-31')
    file=ROOT/'early_735/profile.csv'
    if sha256(file.read_bytes()).hexdigest()!='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e':
        raise ValueError('profile')
    ref=pd.read_csv(file).query("part=='all' and spec=='main'")
    ins=g.profile.initial(panel)
    if list(ins.columns)!=list(ref.ticker) or g.profile.points(list(g.profile.pairs(ins)),'main')!=list(zip(ref.b,ref.l)):
        raise ValueError('initial 2014')
    c=ref.b.to_numpy()/1.e6
    file=ROOT/'early_736/signals.csv'
    if sha256(file.read_bytes()).hexdigest()!='1f8f6e5712fdb24f5831e32cf1618ba9ecf00e6951ee6acbfc51752d95bb4e86':
        raise ValueError('Z')
    z0=pd.read_csv(file).set_index(['branch','s']).sort_index().loc[tag]
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    grid=axis
    path=ROOT/'early_592'/'params.csv'
    if sha256(path.read_bytes()).hexdigest()!='c8a10cdd5ca888e238977e98e319dd30eb41708a410c341473fe4c385e8d5a0a':
        raise ValueError('params')
    params=pd.read_csv(path,float_precision='round_trip',dtype={'block':str})
    archive={h:[] for h in prev.H}
    counts={h:0 for h in prev.H}
    seen={h:np.zeros(17,bool) for h in prev.H}
    old=screen618.timed_support(tag,yr,panel)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        s=axis[(axis>=start)&(axis<=end)]
        sub=panel[panel.date<=pd.Timestamp(end)]
        par=params[params.branch.eq(tag)&params.block.eq(str(b))]
        raw=g.replay(sub,names,start,s,par)
        inputs=g.positions(sub,names,s,raw,grid,c)
        ready,measures,numbers,donors=inputs
        full=ready.all(1)
        np.testing.assert_allclose(measures[full,0,9]*289,z0.loc[s[full].astype(str),'Z'].to_numpy(),atol=1.e-11,rtol=0.)
        key=dict(branch=tag,block=str(b))
        out['masks'].append(dict(**key,sha256=sha256(donors.astype('<u4').tobytes()).hexdigest()))
        for i,name in enumerate(names):
            ok=ready[:,i]
            d=raw[3][ok,i]
            a=numbers[ok,i]
            out['coverage'].append(dict(**key,ticker=name,requests=len(s),ready=ok.sum(),
                    dates=len(np.unique(d)),before=(d<start).sum(),
                    minimum=a.min() if len(a) else None,maximum=a.max() if len(a) else None))
        for ix in [0,len(s)-1]:
            prefix=sub[sub.date<pd.Timestamp(s[ix])]
            short=g.replay(prefix,names,start,s[[ix]],par)
            stop=grid.searchsorted(s[ix])
            for new,original in zip(g.positions(prefix,names,s[[ix]],short,grid[:stop],c),inputs):
                np.testing.assert_array_equal(new,original[[ix]])
            for i,(new,original) in enumerate(zip(short,raw)):
                expected=original[:,[ix]] if i==0 else original if i<=2 else original[[ix]]
                np.testing.assert_array_equal(new,expected)
        key=dict(branch=tag,block=str(b))
        for h in prev.H:
            base=data[tag,h,str(b)]
            features=g.features(raw,h,base)
            y,v=p.labels(sub,s,names,h)
            mask=ready&g.admissible(names,y,v)
            m=(mask&(y>0)).sum(0).min()
            a=next((t for t in old if t['block']==str(b) and t['h']==h),{})
            out['support'].append(dict(**key,h=h,training_days=counts[h],trained=seen[h].sum(),personal=m,
                active=int(counts[h]>=22 and seen[h].all() and m>0),
                available=a.get('available'),eligible=a.get('eligible')))
            if release:
                x=g.signals(raw,inputs,base['XP'],h)
                prices,params0=g.apply(archive[h],start,x,ready,base['XP'])
                out['params'].extend(dict(**key,h=h,**row) for row in params0)
                yield key,str(b)==str(yr),names,s,sub,p.query(sub,s,names)['t'],h,base,prices
                if str(b)!=str(yr):
                    archive[h].append(g.train(s,v,mask,x,y,base['XP']))
            counts[h]+=mask.any(1).sum()
            seen[h]|=mask.any(0)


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
            param=results['params']
            row=param[param.branch.eq(branch)&param.block.eq(outer)&param.h.eq(h)&param.rule.eq(r)]
            good=good and row.identified.item() and row.theta.item()<0.
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,release):
    guard(738,check,738)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue735.py','tests/gl3v_gibrid/test_queue737.py','tests/gl3v_gibrid/test_queue738.py'],check=True)
    if release:
        prior_gate=pd.read_csv(DIR/'gate.csv')
        if len(prior_gate)!=6 or not prior_gate.passed.eq(1).all():
            raise ValueError('gate')
    buffer=io.BytesIO()
    out=outputs()
    prepared=[]
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        prepared.extend(prepare(tag,yr,data,out,release))
    for packet0 in prepared:
        scores(*packet0,buffer,out)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    gate=[]
    for (tag,h),a in result['support'].groupby(['branch','h']):
        active=a.set_index('block').active
        interior=active.index.str.contains('Q')
        n=interior.sum()
        wins=active[interior].sum()
        outer=int(active[~interior].item())
        gate.append(dict(branch=tag,h=h,n=n,wins=wins,outer=outer,
                         passed=int(outer and wins*4>=n*3 and a.available.sum()*4>=n*3 and a.eligible.sum()*4>=n*3)))
    result['gate']=pd.DataFrame(gate)
    if len(result['support'])!=54 or len(result['gate'])!=6:
        raise ValueError('size')
    print(result['gate'])
    DIR.mkdir(exist_ok=True)
    files={}
    if release:
        if not result['gate'].passed.all():
            raise ValueError('support')
        result['decision']=decision(result)
        ledger=result['ledger']
        if len(ledger)!=810:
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
