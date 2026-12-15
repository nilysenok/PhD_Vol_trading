"""К628. Cross-sectional signals on early panels."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, net625 as g
from .screen591 import ROOT,guard,source,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior, cache621

DIR = ROOT/'early_625'


def blocks(yr):
    return list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]


def timed_support(tag,yr,panel):
    rows = prior.timed_support(tag,yr,panel)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    counts = dict.fromkeys(f.H,0)
    for b in blocks(yr)[:-1]:
        beg,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        state = g.states(sub,names)
        for h in f.H:
            ready = g.signals(state,beg,dates,h)[0][:,0,0]>0
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            m = int((mask&(y>0)&ready[:,None]).sum(axis=0).min())
            row = next(r for r in rows if r['h']==h and r['block']==str(b))
            row.update(training_days=counts[h],personal=m,active=int(counts[h]>=22 and m>0))
            counts[h] += int((mask&ready[:,None]).any(axis=1).sum())
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,source(f'{yr}-12-31')))
    for test in ('available','eligible','active'):
        sufficient([dict(r,available=r[test]) for r in rows])
    return rows


def pack(buffer,v):
    raw = np.ascontiguousarray(v,dtype='<f8').tobytes()
    buffer.write(raw)
    return sha256(raw).hexdigest()


def branch(tag,yr,panel,data,out,buffer,extra):
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    archive = {h:[] for h in f.H}
    for b in blocks(yr):
        cut,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=cut)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        side = p.query(sub,days,names)['t']
        st = g.states(sub,names)
        limited = {n:g.states(sub.loc[sub.date<pd.Timestamp(days[n-1])],names) for n in (1,len(days))}
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            features,aligned,w,pairs,last = g.signals(st,cut,days,h)
            for n,prefix in limited.items():
                chk = g.signals(prefix,cut,days[:n],h)
                for exact,part in zip((features[:n],aligned[:n],w,pairs,last),chk):
                    np.testing.assert_array_equal(part,exact)
            for t,dd,a in zip(days,aligned,features[:,0,0]):
                out['dates'].append(dict(**key,s=str(t),u=str(dd[0]),e=str(dd[1]),active=int(a)))
            for k,signal in enumerate(g.CHANNELS):
                for i,name in enumerate(names):
                    for j,donor in enumerate(names):
                        out['graph'].append(dict(**key,signal=signal,ticker=name,donor=donor,
                                                weight=w[k,i,j],pairs=pairs,last=last))
            x = g.design(features,base)
            forecasts,params,scale,loads = g.apply(archive[h],cut,x,base,w,names)
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,features)))
            points = dict(ledger=[],groups=[],params=params,scale=scale,loads=loads,counts=[])
            for j,name in enumerate(names):
                for r in g.MODELS:
                    orig = base['XP'][:,j]
                    changes = np.sum(abs(forecasts[r][:,j]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes))
            y,tp = p.labels(sub,days,names,h)
            evaluate(names,days,str(b)==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = [dict(parent=b,**row) for a,b in g.PAIRS
                               for row in f.gains(days,tp,y,forecasts,[(a,b)])]
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            for r in points['gains']:
                np.testing.assert_allclose(loss[r['parent']]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
            if str(b)!=str(yr):
                archive[h].append(g.train(names,days,x,y,tp,base['XP']))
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
            controls = ['B','XP','T','P','OR','A','G',s+'I',s+'O',s+'C',s+'M',s+'D']
            r = s+'R'
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,export=False,features=False):
    if export and not check:
        raise ValueError('requires --check')
    guard(624,check,625)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_net625.py'],check=True)
    data = {k:[] for k in ('ledger','params','loads','graph','scale','dates','features','counts','gains','groups')}
    data['support'] = support()
    previous = []
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        fresh,part = cache621.load(tag)
        previous.append(part)
        branch(tag,yr,source(f'{yr}-12-31'),fresh,data,buffer,extra)
    old = pd.concat(previous,ignore_index=True)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=1350:
        raise ValueError('count')
    parents = g.PARENTS
    pd.testing.assert_frame_equal(old[old.rule.isin(parents)].reset_index(drop=True),
        ledger[ledger.rule.isin(parents)].reset_index(drop=True),check_exact=True)
    ref = pd.read_csv(ROOT/'early_624/ledger.csv',float_precision='round_trip')
    keys = ['branch','block','h','rule']
    keep = g.RULES[:7]
    pd.testing.assert_frame_equal(ref[ref.rule.isin(keep)].set_index(keys),
        ledger[ledger.rule.isin(keep)].set_index(keys),check_exact=True)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],15)
    files['storage.txt'] = ('features '+str(len(feat))+' '+sha256(feat).hexdigest()+'\n'
                            +'<f8 C '+str(len(stream))+' '+sha256(stream).hexdigest()+'\n').encode()
    files['source.txt'] = (ROOT/'early_618/storage.txt').read_bytes()
    for k in ('graph.csv','features.csv'):
        if (ROOT/'early_624'/k).read_bytes()!=files[k]:
            raise ValueError('input table')
    files['graph.sha256'] = (sha256(files.pop('graph.csv')).hexdigest()+'\n').encode()
    if files['storage.txt'].splitlines()[0]!=(ROOT/'early_624/storage.txt').read_bytes().splitlines()[0]:
        raise ValueError('input stream')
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
