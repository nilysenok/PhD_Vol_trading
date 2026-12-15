"""K695. Separated fit, release and replay."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue692 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621

DIR=ROOT/'early_692'


def outputs():
    return {k:[] for k in ['coeff','fit','distance','ledger','groups','counts','gains','decomposition']}


def scores(key,year,names,days,sub,side,h,index,base,prices,buffer,out):
    y,tp=p.labels(sub,days,names,h)
    forecasts=dict(base)
    stats=dict(ledger=[],groups=[],counts=[])
    for k,(price,cap) in prices.items():
        forecasts[k]=price[:,:,index]
        for j,name in enumerate(names):
            old=base['XP'][:,j]
            change=abs(price[:,j,index]-old)>1.e-14+1.e-10*old
            stats['counts'].append(dict(rule=k,ticker=name,different=change.sum(),
                capped=cap[:,j,index].sum(),observed=len(old)))
    hashes={r:pack(buffer,m) for r,m in forecasts.items()}
    evaluate(names,days,year,y,forecasts,side,hashes,stats)
    pairs=[(k+'R','XP') for k in g.CHANNELS]
    stats['gains']=[dict(parent='XP',**row) for row in f.gains(days,tp,y,forecasts,pairs)]
    stats['decomposition']=list(g.split(y,forecasts))
    loss={r['rule']:r['loss'] for r in stats['ledger']}
    for r in stats['gains']+stats['decomposition']:
        np.testing.assert_allclose(loss['XP']-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
    for k,items in stats.items():
        out[k].extend(dict(**key,h=h,**item) for item in items)


def branch(tag,yr,panel,data,out,buffer,release):
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    names=sorted(panel.ticker.unique())
    current=[]
    for b in blocks(yr):
        key=dict(branch=tag,block=str(b))
        cut,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days=axis[(axis>=cut)&(axis<=end)]
        s=axis[(axis>=np.datetime64('2015-01-01'))&(axis<cut)]
        prefix=panel.loc[panel.date<pd.Timestamp(cut)].copy()
        xp=np.concatenate(current) if current else np.empty((0,17,3))
        v,raw,vt,y=g.archive(prefix,names,s,xp,cut)
        use=~np.isnat(vt).any((1,2))
        past,age=g.feature_rows(v,raw,s[use])
        if len(s) and (use.sum()<22 or len(v)<22 or age[-1]<2):
            raise ValueError('history')
        w=g.design(past)
        fits=g.fit(w,y[use]/xp[use])
        g.check_distances(key,w,fits,out)
        g.records(key,names,fits,int(use.sum()),out)
        for row in out['fit'][-len(g.MODELS):]:
            row.update(one=(age>=1).sum(),two=(age>=2).sum())
        sub=panel.loc[panel.date<=pd.Timestamp(end)]
        for h in prev.H:
            if not (p.labels(sub,days,names,h)[0]>0.).sum(axis=0).min():
                raise ValueError('coverage')
        new=np.stack([data[tag,h,str(b)]['XP'] for h in prev.H],axis=2)
        if str(b)!=str(yr):
            current.append(new)
        if not release:
            continue
        all_days=np.concatenate([s,days])
        all_xp=np.concatenate([xp,new])
        fv,arr,_,_=g.archive(sub,names,all_days,all_xp,end+np.timedelta64(1,'D'))
        np.testing.assert_array_equal(fv[fv<cut],v)
        np.testing.assert_array_equal(arr[fv<cut],raw)
        all_features=g.design(g.feature_rows(fv,arr,days)[0])
        prices=g.forecast(new,all_features,fits)
        for j in (0,len(days)-1):
            d=days[j]
            past=sub.loc[sub.date<pd.Timestamp(d)].copy()
            mask=all_days<d
            vv,aa,_,_=g.archive(past,names,all_days[mask],all_xp[mask],d)
            part=g.design(g.feature_rows(vv,aa,days[j:j+1])[0])
            old=g.forecast(new[j:j+1],part,fits)
            for k in g.MODELS:
                np.testing.assert_array_equal(part[k][0],all_features[k][j])
                for i in [0,1]:
                    np.testing.assert_array_equal(prices[k][i][j],old[k][i][0])
        side=p.query(sub,days,names)['t']
        for j,h in enumerate(prev.H):
            scores(key,str(b)==str(yr),names,days,sub,side,h,j,data[tag,h,str(b)],prices,buffer,out)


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
            controls = list(g.PARENTS)+g.controls(s)
            r = s+'R'
            if r in controls or len(set(controls))!=13:
                raise ValueError('controls')
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,release):
    guard(690,check,692)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue692.py'],check=True)
    support=prev.build(False)['support']
    if (not prev.sufficient(support) or
        pd.DataFrame(support).to_csv(index=False).encode()!=(prev.DIR/'support.csv').read_bytes()):
        raise ValueError('preflight')
    vintage=g.hist.build(False)['support']
    if (not prev.sufficient(vintage) or
        pd.DataFrame(vintage).to_csv(index=False).encode()!=(g.hist.DIR/'support.csv').read_bytes()):
        raise ValueError('target calendar')
    buffer=io.BytesIO()
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,old=cache621.load(tag)
        branch(tag,yr,prev.source(f'{yr}-12-31'),data,out,buffer,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    if len(result['coeff'])!=18*21*51 or len(result['fit'])!=18*21 or len(result['distance'])!=384:
        raise ValueError('models')
    DIR.mkdir(exist_ok=True)
    files={}
    if release:
        result['decision']=decision(result)
        ledger=result['ledger']
        if len(ledger)!=1404:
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
        if check or release and name in ('coeff.csv','fit.csv','distance.csv'):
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
