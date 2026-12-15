"""K662. Calendar-safe cross-task development and signed stream replay."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue659 as g
from .screen591 import ROOT,guard,N,source
from .screen614 import evaluate,sufficient,validate
from . import screen618 as prior, cache621
from .screen656 import pack,blocks

DIR = ROOT/'early_659'
ENDS = [('full',2016),('T2019',2018)]


def get(tag,yr,panel,data):
    if (tag,yr) not in ENDS:
        raise ValueError('branch')
    names=sorted(panel.ticker.unique())
    axis=np.unique(panel.date.to_numpy('datetime64[D]'))
    for b in blocks(yr):
        cut,end=np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days=axis[(axis>=cut)&(axis<=end)]
        base={h:data[tag,h,str(b)] for h in g.H}
        if len(days)!=len(base[1]['XP']):
            raise ValueError('alignment')
        yield names,str(b),cut,end,days,base


def targets(panel,names,end,days):
    sub=panel.loc[panel.date<=pd.Timestamp(end)]
    return [p.labels(sub,days,names,h) for h in g.H]


def support():
    rows=[]
    for tag,yr in ENDS:
        panel=source(f'{yr}-12-31')
        old=prior.timed_support(tag,yr,panel)
        data,_=cache621.load(tag)
        history=[]
        for names,b,cut,end,days,base in get(tag,yr,panel,data):
            _,info,_=g.fit(history,cut,False)
            available=eligible=-1
            minimum=-1
            if b!=str(yr):
                ref=[r for r in old if r['block']==b]
                assert len(ref)==3
                available=min(r['available'] for r in ref)
                eligible=min(r['eligible'] for r in ref)
                lab=targets(panel,names,end,days)
                minimum=min(int((g.admissible(names,y,v)&(y>0)).sum(axis=0).min()) for y,v in lab)
                history.append(g.sample(names,days,g.features(base),base,lab))
            rows.append(dict(branch=tag,block=b,available=available,eligible=eligible,minimum=minimum,
                             passed=int(info['active'] and minimum!=0),**info))
    return rows


def viable(rows):
    for tag,yr in ENDS:
        a=[r for r in rows if r['branch']==tag]
        assert a[-1]['block']==str(yr)
        if not a[-1]['passed'] or any(sum(r[t] for r in a[:-1])*4<3*(len(a)-1)
                                      for t in ('available','eligible','passed')):
            raise ValueError('support')


def truncate(base,k):
    return {h:{m:v[:k].copy() for m,v in z.items()} for h,z in base.items()}


def branch(tag,yr,panel,data,out,buffer,extra):
    history=[]
    records=[]
    for names,b,cut,end,days,base in get(tag,yr,panel,data):
        head=dict(branch=tag,block=b)
        coef,info,mu=g.fit(history,cut)
        out['fit'].append(dict(**head,**info))
        for r in mu:
            out['moments'].append(dict(**head,ticker=names[r.pop('index')],**r))
        past=panel.loc[panel.date<pd.Timestamp(cut)].copy()
        for sample,(last,d,org) in zip(history,records):
            rebuilt=g.sample(names,d,g.features(org),org,targets(past,names,last,d))
            for u,v in zip(sample,rebuilt):
                np.testing.assert_array_equal(u,v)
        x=g.features(base)
        pred,parts=g.apply(x,base,coef)
        for n in (1,len(days)):
            short=truncate(base,n)
            xx=g.features(short)
            np.testing.assert_array_equal(x[:,:n],xx)
            temp,_=g.apply(xx,short,coef)
            for h in g.H:
                for m,z in temp[h].items():
                    np.testing.assert_array_equal(pred[h][m][:n],z)
        hashes={h:{r:pack(buffer,v) for r,v in pred[h].items()} for h in g.H}
        lab=targets(panel,names,end,days)
        sub=panel.loc[panel.date<=pd.Timestamp(end)]
        side=p.query(sub,days,names)['t']
        for j,h in enumerate(g.H):
            key=dict(**head,h=h)
            forecasts=pred[h]
            y,tp=lab[j]
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,x[j])))
            points=dict(ledger=[],groups=[],counts=[],gains=[])
            for i,name in enumerate(names):
                orig=base[h]['XP'][:,i]
                for r in g.MODES:
                    changes=np.sum(abs(forecasts[r][:,i]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes))
            evaluate(names,days,b==str(yr),y,forecasts,side,hashes[h],points)
            loss={r['rule']:r['loss'] for r in points['ledger']}
            points['decomposition']=list(g.split(y,forecasts))
            points['transfer']=[]
            for channel in g.CHANNELS:
                rule=channel+'R'
                for parent in ['XP','F0']+[channel+m for m in 'EDKLU']:
                    row=f.gains(days,tp,y,forecasts,[(rule,parent)])
                    points['gains'].append(dict(parent=parent,**next(row)))
                rows=list(g.transport(y,forecasts,parts,names,j,channel))
                points['transfer'].extend(rows)
                for col,suffix in [('gain','R'),('gainE','E')]:
                    np.testing.assert_allclose(sum(r[col] for r in rows),
                                               loss['XP']-loss[channel+suffix],atol=1.e-11,rtol=1.e-10)
            for r in points['gains']+points['decomposition']:
                np.testing.assert_allclose(loss[r.get('parent','XP')]-loss[r['signal']],r['gain'],atol=1.e-11)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
        if b!=str(yr):
            history.append(g.sample(names,days,x,base,lab))
            records.append((end,days,base))
        print(tag,b,'frozen',flush=True)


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
            controls = list(g.PARENTS)+['F0']+[s+m for m in 'EDKLU']
            r = s+'R'
            if r in controls or len(set(controls))!=11 or a[controls+[r]].isna().any().any():
                raise ValueError('control list')
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,export=False,features=False):
    if export and not check:
        raise ValueError('requires --check')
    guard(657,check,659)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue659.py'],check=True)
    data = {k:[] for k in ('ledger','moments','fit','features','counts','gains','groups','decomposition','transfer')}
    data['support'] = support()
    try:
        viable(data['support'])
    except ValueError:
        payload = pd.DataFrame(data['support']).to_csv(index=False).encode()
        DIR.mkdir(exist_ok=True)
        dst = DIR/'support.csv'
        if check:
            if dst.read_bytes()!=payload:
                raise ValueError('support changed')
        else:
            with dst.open('xb') as f0:
                f0.write(payload)
        if export:
            raise ValueError('no forecasts')
        print('Insufficient historical support')
        return
    previous = []
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        fresh,part = cache621.load(tag)
        previous.append(part)
        branch(tag,yr,source(f'{yr}-12-31'),fresh,data,buffer,extra)
    old = pd.concat(previous,ignore_index=True)
    check0=pd.read_csv(ROOT/'early_657'/'ledger.csv')
    assert [r['sha256'] for r in data['ledger'] if r['rule']=='F0']==check0.loc[check0.rule.eq('R'),'sha256'].tolist()
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=1296:
        raise ValueError('count')
    parents = g.PARENTS
    pd.testing.assert_frame_equal(old[old.rule.isin(parents)].reset_index(drop=True),
        ledger[ledger.rule.isin(parents)].reset_index(drop=True),check_exact=True)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],19)
    files['storage.txt'] = ('features '+str(len(feat))+' '+sha256(feat).hexdigest()+'\n'
                            +'<f8 C '+str(len(stream))+' '+sha256(stream).hexdigest()+'\n').encode()
    files['source.txt'] = (ROOT/'early_618/storage.txt').read_bytes()
    for name,payload in files.items():
        path = DIR/name
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(path)
        else:
            with path.open('xb') as f:
                f.write(payload)
    if export:
        return feat if features else stream


if __name__=='__main__':
    if '--stream' in sys.argv or '--features' in sys.argv:
        import os
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run('--check' in sys.argv,True,'--features' in sys.argv))
    else:
        run('--check' in sys.argv)
