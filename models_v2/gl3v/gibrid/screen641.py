"""К644. Conditional transfer reliability on early panels."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue641 as g
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior, cache621

DIR = ROOT/'early_641'


def blocks(yr):
    return list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]


def timed_support(tag,yr,panel,axis,raw):
    rows = prior.timed_support(tag,yr,panel)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    counts = dict.fromkeys(f.H,0)
    seen = {h:np.zeros(17,bool) for h in f.H}
    for b in blocks(yr)[:-1]:
        beg,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        ready = g.signals(axis,raw,dates)[0][:,:,2]>0
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            m = int((mask&(y>0)&ready).sum(axis=0).min())
            row = next(r for r in rows if r['h']==h and r['block']==str(b))
            row.update(training_days=counts[h],personal=m,trained=int(seen[h].sum()),
                       active=int(counts[h]>=22 and seen[h].all() and m>0))
            seen[h] |= (mask&ready).any(axis=0)
            counts[h] += int((mask&ready).any(axis=1).sum())
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,*g.panel_data(f'{yr}-12-31')))
    for test in ('available','eligible','active'):
        sufficient([dict(r,available=r[test]) for r in rows])
    return rows


def pack(buffer,v):
    raw = np.ascontiguousarray(v,dtype='<f8').tobytes()
    buffer.write(raw)
    return sha256(raw).hexdigest()


def branch(tag,yr,panel,axis,raw,data,out,buffer,extra):
    names = sorted(panel.ticker.unique())
    archive = {h:[] for h in f.H}
    for b in blocks(yr):
        cut,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=cut)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        side = p.query(sub,days,names)['t']
        features,aligned = g.signals(axis,raw,days)
        prefixes = []
        for n in (1,len(days)):
            stop = axis.searchsorted(days[n-1])
            first,prev = g.signals(axis[:stop],raw[:stop],days[:n])
            np.testing.assert_array_equal(features[:n],first)
            np.testing.assert_array_equal(aligned[:n],prev)
            prefixes.append(first)
        for t,dd,a in zip(days,aligned,features):
            for name,r in zip(names,a):
                out['dates'].append(dict(branch=tag,block=str(b),s=str(t),ticker=name,
                    d=str(dd),slots=int(r[0]),adj=int(r[1]),active=int(r[2]),E=r[3],V=r[4]))
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            forecasts,params,stream,cells = g.apply(archive[h],cut,features,base,prefixes)
            out['coverage'].append(dict(**key,active=int(stream[:,:,2].sum())))
            members = g.members(features,np.array([a['count'] for a in cells]))
            for s,n in zip(days,members.sum(axis=1)):
                out['members'].append(dict(**key,s=str(s),n=n))
            for item in cells:
                item['ticker'] = names[item['ticker']]
                out['cells'].append(dict(**key,**item))
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,stream)))
            points = dict(ledger=[],groups=[],params=params,counts=[],decomposition=[])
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
            points['decomposition'] = list(g.split(y,forecasts))
            for r in points['gains']+points['decomposition']:
                np.testing.assert_allclose(loss[r.get('parent','XP')]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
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
            controls = ['B','XP','T','P','OR',s+'L',s+'E',s+'G',s+'U',s+'C']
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
    guard(639,check,641)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue641.py'],check=True)
    data = {k:[] for k in ('ledger','cells','params','coverage','dates','features','counts','gains','groups','decomposition','members')}
    data['support'] = support()
    reference = ROOT/'early_636'
    if pd.DataFrame(data['support']).to_csv(index=False).encode()!=(reference/'support.csv').read_bytes():
        raise ValueError('support')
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
    # Only identities, no scores from the earlier round.
    cols = ['branch','block','h','rule','sha256']
    ref = pd.read_csv(ROOT/'early_640/ledger.csv',usecols=cols)
    idx = cols[:-1]
    direct = ref[ref.rule.str.endswith('R') & ref.rule.ne('OR')].set_index(idx)
    sibling = ledger[ledger.rule.isin([k+'G' for k in g.CHANNELS])][cols].copy()
    sibling['rule'] = sibling.rule.str[0]+'R'
    pd.testing.assert_series_equal(sibling.set_index(idx).sha256,direct.sha256)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    for old in ['dates.csv','features.csv','coverage.csv']:
        if files[old]!=(reference/old).read_bytes():
            raise ValueError(old)
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],14)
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
