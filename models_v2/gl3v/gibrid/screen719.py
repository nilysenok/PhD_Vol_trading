"""K722. Conditional contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue719 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621, queue704, queue711, queue718

DIR=ROOT/'early_719'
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


def setup(panel,names,past,start):
    panel=panel[panel.date<pd.Timestamp(start)]
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    raw=queue711.quantized(panel,axis,names)
    h,x=queue711.before(raw,axis.searchsorted(past))
    v,y=prev.calendar(panel,names,past,start,True)
    z=[queue718.panel(names,raw,axis,past,v[:,:,j],horizon,h)[0]
       for j,horizon in enumerate(prev.H)]
    return v,x,z,y


def branch(tag,yr,panel,data,out,buffer,release):
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    days=axis[axis>=np.datetime64('2015-01-01')]
    xp=np.concatenate([np.stack([data[tag,h,str(b)]['XP'] for h in prev.H],2)
                       for b in blocks(yr)])
    raw=queue711.quantized(panel,axis,names)
    _,flags=queue711.before(raw,axis.searchsorted(days))
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        before=days<start
        ask=(~before)&(days<=end)
        s=days[ask]
        sub=panel[panel.date<=pd.Timestamp(end)]
        v,x,z,y=setup(panel,names,days[before],start)
        current=flags[ask]
        snapshots=[]
        for t in (s[0],s[-1]):
            short=sub[sub.date<pd.Timestamp(t)]
            pre=axis[axis<t]
            _,state=queue711.before(queue711.quantized(short,pre,names),np.array([len(pre)]))
            snapshots.append(state)
            for original,new in zip((v,x,z,y),setup(short,names,days[before],start)):
                np.testing.assert_array_equal(original,new)
        check=np.concatenate(snapshots)
        np.testing.assert_array_equal(check,current[[0,-1]])
        if release:
            side=p.query(sub,s,names)['t']
        for j,h in enumerate(prev.H):
            key=dict(branch=tag,block=str(b),h=h)
            prices={}
            for k,ch in enumerate(g.CHANNELS,1):
                info,params,table=g.fit(dict(**key,channel=ch),names,v[:,:,j],x[:,:,k],
                        z[j][:,:,k-1,:],y[:,:,j],xp[before,:,j],current[:,:,k],release)
                out['support'].extend(info)
                if release:
                    out['params'].extend(params)
                    values=g.predict(table,current[:,:,k],xp[ask,:,j])
                    cut=g.predict(table,check[:,:,k],xp[ask,:,j][[0,-1]])
                    np.testing.assert_array_equal(values[[0,-1]],cut)
                    if not (np.isfinite(values)&(values>0.)).all():
                        raise ValueError('price')
                    for l,suffix in enumerate(g.PARTS):
                        prices[ch+suffix]=values[:,:,l]
            if release:
                base=data[tag,h,str(b)]
                scores(dict(branch=tag,block=str(b)),str(b)==str(yr),names,s,sub,side,h,base,prices,buffer,out)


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
    guard(717,check,719)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue719.py'],check=True)
    lock=dict(masks='c5c340a03f4d7022f5b8414865a1aa890d3485c8b12a81f58a312fbe4a697189',
              rows='272be315e4f7e67fc386ad99758281744f45e07a43adf174b74eb4350e298c42',
              support='70a463e602e7cd0ea915f02aefc224262af6b091561811510f243fda85618fc5',
              gate='750da514a9182c16a6f6c57d5845d56371876c6c1417660ca27ed503aa6e1e25')
    parent=ROOT/'early_718'
    for k,want in lock.items():
        if sha256((parent/(k+'.csv')).read_bytes()).hexdigest()!=want:
            raise ValueError(k)
    passed=pd.read_csv(parent/'gate.csv').passed
    if len(passed)!=18 or not passed.eq(1).all():
        raise ValueError('prior')
    if release:
        prior_gate=pd.read_csv(DIR/'gate.csv')
        if len(prior_gate)!=18 or not prior_gate.passed.eq(1).all():
            raise ValueError('gate')
    buffer=io.BytesIO()
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,prev.source(f'{yr}-12-31'),data,out,buffer,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    result['gate']=pd.DataFrame([dict(channel=ch,**row) for ch in g.CHANNELS
            for row in queue704.decisions(result['support'].query('channel==@ch'))])
    if len(result['support'])!=2754 or len(result['gate'])!=18:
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
