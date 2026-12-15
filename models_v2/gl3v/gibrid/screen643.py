"""К646. Four-name breadth on early panels."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue643 as g
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior, cache621

DIR = ROOT/'early_643'


def blocks(yr):
    return list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]


from . import screen642 as previous
from .screen642 import axes,pack,decision


def extract(clock,axis,known,raw,days,values):
    features,aligned = g.signals(clock,axis,days,values)
    for n in (1,len(days)):
        stop = axis.searchsorted(days[n-1])
        past = g.parent.clocks(axis[:stop],raw[:stop],known[:stop])
        # Each pair on a given day is a function only of that day's bars.
        start = axis.searchsorted(days[0])
        earliest = aligned[:n][~np.isnat(aligned[:n])]
        left = axis.searchsorted(earliest.min()) if len(earliest) else start
        subset = g.paired(raw[left:stop])
        first,prev = g.signals(past,axis[left:stop],days[:n],subset)
        np.testing.assert_array_equal(features[:n],first)
        np.testing.assert_array_equal(aligned[:n],prev)
        if n==1:
            train_clock = past
    return features,aligned,train_clock


def timed_support(tag,yr,panel,axis,raw):
    old = previous.timed_support(tag,yr,panel,axis,raw)
    names = sorted(panel.ticker.unique())
    known = axes(panel,names,axis)
    clock = g.parent.clocks(axis,raw,known)
    values = g.paired(raw)
    archive = {h:[] for h in f.H}
    rows = []
    for period in blocks(yr):
        beg,end = np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        x,_,_ = extract(clock,axis,known,raw,dates,values)
        if str(period)==str(yr):
            continue
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            events = g.outcomes(clock,dates,v,h)
            data = g.merged(archive[h],beg)
            for j,key in enumerate(g.CHANNELS):
                base = next(r for r in old if r['h']==h and r['block']==str(period) and r['signal']==key)
                m = int((mask&(y>0)&(x[:,:,2+j]>0)).sum(axis=0).min())
                info = {}
                for mode in 'RLGE':
                    _,n,_,vary,_,count,_ = g.prepare(data,j,mode)
                    info['days'+mode] = count
                    info['min'+mode] = int((n*vary).min())
                active = int(base['active'] and m>0 and all(
                    info['days'+k]>=22 and info['min'+k]>0 for k in 'RLGE'))
                rows.append(dict(base,minimum_now=m,**info,active_size=active))
            archive[h].append(g.sample(names,dates,x,y,v,events))
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,*g.panel_data(f'{yr}-12-31')))
    ref = ROOT/'early_642/support.csv'
    if pd.DataFrame(rows)[pd.read_csv(ref,nrows=0).columns].to_csv(index=False).encode()!=ref.read_bytes():
        raise ValueError('parent support')
    return rows


def viable(rows):
    previous.viable(rows)
    for k in g.CHANNELS:
        sufficient([dict(r,available=r['active_size']) for r in rows if r['signal']==k])


def branch(tag,yr,panel,axis,raw,data,out,buffer,extra):
    names = sorted(panel.ticker.unique())
    known = axes(panel,names,axis)
    archive = {h:[] for h in f.H}
    clock = g.parent.clocks(axis,raw,known)
    values = g.paired(raw)
    for b in blocks(yr):
        cut,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=cut)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        side = p.query(sub,days,names)['t']
        features,aligned,train_clock = extract(clock,axis,known,raw,days,values)
        for t,dd,a in zip(days,aligned,features):
            for name,d,r in zip(names,dd,a):
                out['dates'].append(dict(branch=tag,block=str(b),s=str(t),ticker=name,
                    u=str(d),pairs=int(r[0]),seen=int(r[1]),
                    **{label+str(i):int(r[offset+i]) for label,offset in
                       [('count',2),('age',8)] for i in range(6)}))
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            forecasts,prob,params,changes = g.apply(train_clock,archive[h],cut,features,base,h)
            for item in params:
                item['ticker'] = names[item.pop('index')]
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,features)))
            for k in g.CHANNELS:
                digest = sha256(np.ascontiguousarray(prob[k+'R'][1],dtype='<f8').tobytes()).hexdigest()
                out['probability'].append(dict(**key,rule=k+'R',sha256=digest))
            points = dict(ledger=[],groups=[],params=params,counts=[],decomposition=[])
            for j,name in enumerate(names):
                for r in g.MODELS:
                    orig = base['XP'][:,j]
                    changes = np.sum(abs(forecasts[r][:,j]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes))
            y,tp = p.labels(sub,days,names,h)
            events = g.outcomes(clock,days,tp,h)
            for rule in g.MODELS:
                out['effects'].append(dict(**key,rule=rule,**g.diagnostic(events,y,forecasts,rule,changes[rule])))
            evaluate(names,days,str(b)==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = [dict(parent=b0,**row) for a,b0 in g.PAIRS
                               for row in f.gains(days,tp,y,forecasts,[(a,b0)])]
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            for z in out['effects'][-len(g.MODELS):]:
                np.testing.assert_allclose(z['hit']+z['rest'],
                    loss[z['rule'][0]+'C']-loss[z['rule']],atol=1.e-11,rtol=1.e-10)
            points['decomposition'] = list(g.split(y,forecasts))
            for r in points['gains']+points['decomposition']:
                np.testing.assert_allclose(loss[r.get('parent','XP')]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
            if str(b)!=str(yr):
                archive[h].append(g.sample(names,days,features,y,tp,events,base['XP']))
        print(tag,b,'frozen',flush=True)


def run(check,export=False,features=False):
    if export and not check:
        raise ValueError('requires --check')
    guard(642,check,643)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue643.py'],check=True)
    data = {k:[] for k in ('ledger','params','dates','features','counts','gains','groups','decomposition','probability','effects')}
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
        branch(tag,yr,*g.panel_data(f'{yr}-12-31'),fresh,data,buffer,extra)
    old = pd.concat(previous,ignore_index=True)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=1242:
        raise ValueError('count')
    parents = g.PARENTS
    pd.testing.assert_frame_equal(old[old.rule.isin(parents)].reset_index(drop=True),
        ledger[ledger.rule.isin(parents)].reset_index(drop=True),check_exact=True)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    pp = result['probability']
    assert pp[pp.block.str.startswith('2015Q')].groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    idx = ['branch','block','h','rule']
    for file,z in [('probability',pp),('ledger',ledger[ledger.rule.isin(['FC','PC','RC'])])]:
        target = z[idx+['sha256']].copy()
        target['rule'] = target.rule.str[0]+'R'
        before = pd.read_csv(ROOT/f'early_642/{file}.csv',usecols=idx+['sha256'])
        pd.testing.assert_series_equal(target.set_index(idx).sha256,
            before[before.rule.isin(['FR','PR','RR'])].set_index(idx).sha256)
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],26)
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
