"""К635. Early answers to long forecasts on early panels."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue632 as g
from .screen591 import ROOT,guard,source,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior, cache621

DIR = ROOT/'early_632'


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
        origin,rv = histories(sub,names)
        ready = g.align(origin,rv,names,dates)[4]>=2
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            m = int((mask&(y>0)&ready).sum(axis=0).min())
            row = next(r for r in rows if r['h']==h and r['block']==str(b))
            row.update(training_days=counts[h],personal=m,active=int(counts[h]>=22 and m>0))
            counts[h] += int((mask&ready).any(axis=1).sum())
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


def histories(sub,names):
    z = sub.loc[sub.date>='2015-01-01'].pivot(index='date',columns='ticker',values='rv')[names]
    return z.index.to_numpy('datetime64[D]'),z.to_numpy(float)


def branch(tag,yr,panel,data,out,buffer,extra,reference=None):
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    archive = {h:[] for h in f.H}
    used = []
    for b in blocks(yr):
        cut,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=cut)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        side = p.query(sub,days,names)['t']
        used.append(str(b))
        origin,rv = histories(sub,names)
        xp = {q:np.concatenate([data[tag,q,m]['XP'] for m in used]) for q in (1,5)}
        features,aligned,stats = g.signals(origin,rv,names,xp,days)
        prefixes = []
        for n in (1,len(days)):
            stop = origin.searchsorted(days[n-1])
            first,prev,info = g.signals(origin[:stop],rv[:stop],names,
                                 {q:a[:stop] for q,a in xp.items()},days[:n])
            np.testing.assert_array_equal(features[:n],first)
            np.testing.assert_array_equal(aligned[:n],prev)
            prefixes.append(first)
            if n==len(days) and stats!=info:
                raise ValueError('alignment')
        out['coverage'].append(dict(branch=tag,block=str(b),**stats))
        for t,dd,a in zip(days,aligned,features):
            for name,st,r in zip(names,dd,a):
                out['dates'].append(dict(branch=tag,block=str(b),s=str(t),ticker=name,
                    pending=int(r[0]),closed=int(r[1]),**dict(zip(g.DATES,map(str,st)))))
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            forecasts,params = g.apply(archive[h],cut,features,base,prefixes)
            if reference is not None:
                for now,old in [('MZ','MR'),('IZ','IE'),('BZ','BR')]:
                    np.testing.assert_allclose(forecasts[now],reference[tag,h,str(b),old],
                                               rtol=1.e-10,atol=1.e-14)
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,features)))
            points = dict(ledger=[],groups=[],params=params,counts=[])
            for j,name in enumerate(names):
                for r in g.MODELS:
                    orig = base['XP'][:,j]
                    changes = np.sum(abs(forecasts[r][:,j]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes))
            y,tp = p.labels(sub,days,names,h)
            evaluate(names,days,str(b)==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = [dict(parent=b0,**row) for a,b0 in g.PAIRS
                               for row in f.gains(days,tp,y,forecasts,[(a,b0)])]
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            for r in points['gains']:
                np.testing.assert_allclose(loss[r['parent']]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
            if str(b)!=str(yr):
                archive[h].append(g.train(names,days,features,y,tp,base))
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
            controls = ['B','XP','T','P','OR','A',s+'L',s+'F',s+'E',s+'G',s+'W',s+'Z']
            r = s+'R'
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def prior_stream():
    repo = ROOT.parents[2]
    path = ROOT/'early_631'/'ledger.csv'
    if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(repo))],cwd=repo)!=path.read_bytes():
        raise ValueError('prior ledger')
    old = pd.read_csv(path,dtype={'block':str})
    stream = subprocess.check_output([sys.executable,'-W','error','-m',
                                     'models_v2.gl3v.gibrid.screen631','--check','--stream'])
    validate(stream,old)
    pos,ref = 0,{}
    for r in old.itertuples():
        if r.rule in ('MR','IE','BR'):
            ref[r.branch,r.h,r.block,r.rule] = np.frombuffer(
                stream,dtype='<f8',count=r.days*17,offset=pos).reshape(-1,17)
        pos += r.days*17*8
    return ref


def run(check,export=False,features=False):
    if export and not check:
        raise ValueError('requires --check')
    guard(630,check,632)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue632.py'],check=True)
    data = {k:[] for k in ('ledger','params','coverage','dates','features','counts','gains','groups')}
    data['support'] = support()
    reference = prior_stream()
    previous = []
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        fresh,part = cache621.load(tag)
        previous.append(part)
        branch(tag,yr,source(f'{yr}-12-31'),fresh,data,buffer,extra,reference)
    old = pd.concat(previous,ignore_index=True)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=1458:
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
    validate(feat,result['features'],21)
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
