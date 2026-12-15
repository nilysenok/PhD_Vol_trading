"""K709. Transferred contribution screen on separate early branches."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue706 as g, queue687 as prev
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,validate
from .screen686 import blocks,pack
from . import cache621, screen704 as prior, queue704, queue703

DIR=ROOT/'early_706'
PRE=('normalization',)


def outputs():
    return {k:[] for k in ['support','cells','mass','ledger','groups','counts','gains','decomposition','normalization','interaction']}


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
    stats['interaction']=list(g.interaction(y,forecasts))
    for r in stats['interaction']:
        g.old.close(loss['XP']-loss[r['mode']+r['signal']],r['total'])
    for k,items in stats.items():
        out[k].extend(dict(**key,h=h,**item) for item in items)


def branch(tag,yr,panel,data,out,buffer,release):
    names,days,xp,q,c=prior.features(tag,yr,panel,data)
    for b in blocks(yr):
        start,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        before=days<start
        ask=(~before)&(days<=end)
        axis=days[ask]
        sub=panel[panel.date<=pd.Timestamp(end)]
        v,y=prev.calendar(panel[panel.date<pd.Timestamp(start)],names,days[before],start,True)
        outer=str(b)==str(yr)
        for t in (np.flatnonzero(ask)[0],np.flatnonzero(ask)[-1]):
            state=queue703.data(sub[sub.date<pd.Timestamp(days[t])],names)
            for i,name in enumerate(names):
                a,z,_=queue703.query(state,names,name,days[t:t+1],xp[t:t+1,i])
                np.testing.assert_array_equal(q[t,i],a[0])
                np.testing.assert_array_equal(c[t,i],z[0])
        if release:
            side=p.query(sub,axis,names)['t']
        for j,h in enumerate(prev.H):
            key=dict(branch=tag,block=str(b),h=h)
            fit=g.train(v[:,:,j],y[:,:,j],q[before,:,j],c[before,:,j],xp[before,:,j],c[ask,:,j],
                        key,names,out,outer)
            if release:
                prices=g.predict(fit,c[ask,:,j],xp[ask,:,j])
                base=data[tag,h,str(b)]
                scores(dict(branch=tag,block=str(b)),outer,names,axis,sub,side,h,base,prices,buffer,out)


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
            if r in controls or len(set(controls))!={'S':24,'V':30,'A':50}[s]:
                raise ValueError('controls')
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,release):
    guard(705,check,706)
    subprocess.run([sys.executable,'-W','error','-m','pytest','-q','tests/gl3v_gibrid/test_queue705.py','tests/gl3v_gibrid/test_queue706.py'],check=True)
    prior.run(True)
    buffer=io.BytesIO()
    out=outputs()
    for tag,yr in cache621.ENDS.items():
        data,_=cache621.load(tag)
        branch(tag,yr,prev.source(f'{yr}-12-31'),data,out,buffer,release)
    result={k:pd.DataFrame(v) for k,v in out.items() if v}
    result['gate']=pd.DataFrame(queue704.decisions(result['support']))
    if (len(result['support'])!=918 or len(result['gate'])!=6 or len(result['mass'])!=306
        or len(result['cells'])!=23*result['support'].ready.sum()):
        raise ValueError('size')
    print(result['gate'])
    DIR.mkdir(exist_ok=True)
    for k in ('support','mass','cells','gate'):
        if (ROOT/'early_705'/(k+'.csv')).read_bytes()!=result.pop(k).to_csv(index=False).encode():
            raise ValueError(k)
    if len(result['normalization'])!=918:
        raise ValueError('normalization')
    files={}
    if release:
        if len(result['interaction'])!=324:
            raise ValueError('support')
        result['decision']=decision(result)
        ledger=result['ledger']
        if len(ledger)!=2862:
            raise ValueError('count')
        ref=pd.read_csv(prev.ROOT/'early_705/ledger.csv',float_precision='round_trip',dtype={'block':str})
        pd.testing.assert_frame_equal(ref.reset_index(drop=True),
            ledger[ledger.rule.isin([*g.PARENTS,*g.old.MODELS])].reset_index(drop=True),check_exact=True)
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
