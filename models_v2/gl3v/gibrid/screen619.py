"""К622. Early S01 replay, individual forecasts with delayed responses."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, open619 as g
from .screen591 import ROOT,guard,source,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior

DIR = ROOT/'early_619'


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
        ready = np.stack([sub.loc[sub.ticker.eq(k)&sub.date.ge(pd.Timestamp(beg)),'date']
                          .to_numpy('datetime64[D]').searchsorted(dates)>0 for k in names],axis=1)
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            m = int((mask&ready&(y>0)).sum(axis=0).min())
            row = next(r for r in rows if r['h']==h and r['block']==str(b))
            row.update(training_days=counts[h],personal=m,active=int(counts[h]>=22 and m>0))
            counts[h] += int(mask.any(axis=1).sum())
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,source(f'{yr}-12-31')))
    for test in ('available','eligible','active'):
        sufficient([dict(r,available=r[test]) for r in rows])
    return rows


def experts():
    packet = subprocess.check_output([sys.executable,'-W','error','-m',
                                      'models_v2.gl3v.gibrid.screen618','--check','--stream'])
    prior = ROOT/'early_618'
    if (prior/'storage.txt').read_text().splitlines()[-1]!=f'<f8 C {len(packet)} {sha256(packet).hexdigest()}':
        raise ValueError('source checksum')
    old = pd.read_csv(prior/'ledger.csv',float_precision='round_trip')
    validate(packet,old)
    pos = 0
    data = {}
    for r in old.itertuples():
        size = r.days*N
        if r.rule in g.PARENTS:
            data.setdefault((r.branch,r.h,r.block),{})[r.rule] = np.frombuffer(
                packet,dtype='<f8',count=size,offset=pos).reshape(-1,N)
        pos += 8*size
    return data,old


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
        path = f.trajectory(sub,names,cut)
        short = {n:f.trajectory(sub.loc[sub.date<pd.Timestamp(days[n-1])],names,cut)
                 for n in (1,len(days))}
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            features,count = g.signals(path,days,h,base)
            for n,prefix in short.items():
                chk = g.signals(prefix,days[:n],h,{r:v[:n] for r,v in base.items()})
                np.testing.assert_array_equal(chk[0],features[:n])
                np.testing.assert_array_equal(chk[1],count[:n])
            x = g.design(features,base)
            forecasts,params = g.apply(archive[h],cut,x,base)
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,features)))
            points = dict(ledger=[],groups=[],params=params,counts=[])
            for j,name in enumerate(names):
                for r in g.MODELS:
                    orig = base['OR'][:,j]
                    changes = np.sum(abs(forecasts[r][:,j]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes,
                                                 pending=count[:,j].sum()))
            y,tp = p.labels(sub,days,names,h)
            evaluate(names,days,str(b)==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = list(f.gains(days,tp,y,forecasts,[(k+'R','OR') for k in g.CHANNELS]))
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            for r in points['gains']:
                np.testing.assert_allclose(loss['OR']-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
            if str(b)!=str(yr):
                archive[h].append(g.train(names,days,x,y,tp,base['OR']))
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
            controls = ['B','XP','T','P','OR','F',s+'K',s+'C']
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
    guard(618,check,619)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_open619.py'],check=True)
    data = {k:[] for k in ('ledger','params','features','counts','gains','groups')}
    data['support'] = support()
    fresh,old = experts()
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,source(f'{yr}-12-31'),fresh,data,buffer,extra)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=810:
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
    validate(feat,result['features'],3)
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
