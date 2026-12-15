"""К621. Early S01 replay, individual forecasts with delayed responses."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, feedback618 as g
from .screen591 import ROOT,guard,source,N
from .screen614 import evaluate,preflight,sufficient,validate
from .joint614 import calendar

DIR = ROOT/'early_618'


def blocks(yr):
    return list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]


def timed_support(tag,yr,panel):
    rows = list(preflight(tag,yr,panel))
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    first = {h:np.full(N,np.datetime64('NaT','D')) for h in f.H}
    for b in blocks(yr)[:-1]:
        beg,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        ready,_ = calendar(panel,names,dates,beg)
        for h in f.H:
            y,v = p.labels(panel,dates,names,h)
            usable = ready[:,None] & (y>0.) & ~((v==g.BREAK)&(np.array(names)=='IRAO'))
            for j in np.flatnonzero(np.isnat(first[h])):
                if usable[:,j].any():
                    first[h][j] = v[usable[:,j],j][0]
            count = ((dates[:,None]>first[h]) & usable & (v<=end)).sum(axis=0)
            r = next(r for r in rows if r['h']==h and r['block']==str(b))
            r.update(minimum=int(count.min()),eligible=int(r['available'] and count.min()>0))
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,source(f'{yr}-12-31')))
    sufficient(rows)
    sufficient([dict(r,available=r['eligible']) for r in rows])
    return rows


def experts():
    packet = subprocess.check_output([sys.executable,'-W','error','-m',
                                      'models_v2.gl3v.gibrid.screen616','--check','--stream'])
    prior = ROOT/'early_616'
    if (prior/'storage.txt').read_text().splitlines()[-1]!=f'<f8 C {len(packet)} {sha256(packet).hexdigest()}':
        raise ValueError('source checksum')
    old = pd.read_csv(prior/'ledger.csv',float_precision='round_trip')
    validate(packet,old)
    pos = 0
    data = {}
    for r in old.itertuples():
        size = r.days*N
        if r.rule in ('B','XP','T'):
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
    z = panel.pivot(index='date',columns='ticker',values='rv')[names]
    z = z.loc[z.index>='2015-01-01']
    dates = z.index.to_numpy('datetime64[D]')
    codes = np.array([str(d) for d in z.index.to_period('Q')])
    codes[z.index.year==yr] = str(yr)
    tracks = {}
    labels = [str(b) for b in blocks(yr)]
    assert list(pd.unique(codes))==labels
    for h in f.H:
        xp,direct = [np.concatenate([data[tag,h,b][r] for b in labels]) for r in ['XP','T']]
        tracks[h] = g.history(names,h,dates,codes,z.to_numpy(float),xp,direct)
    for b in labels:
        at = codes==b
        days = dates[at]
        end = panel.loc[panel.date<=pd.Timestamp(days[-1])]
        side = p.query(end,days,names)['t']
        for h in f.H:
            key = dict(branch=tag,block=b,h=h)
            w,n,last = [a[at] for a in tracks[h]]
            forecasts = g.combine(data[tag,h,b],w)
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,w)))
            points = dict(ledger=[],groups=[])
            for j,name in enumerate(names):
                out['maturity'].append(dict(**key,ticker=name,n0=n[0,j],n1=n[-1,j],
                                            v0=str(last[0,j]),v1=str(last[-1,j])))
                for k,r in enumerate(g.WEIGHTS):
                    p0 = w[:,j,k]
                    out['weights'].append(dict(**key,ticker=name,rule=r,low=p0.min(),mean=p0.mean(),
                         high=p0.max(),changes=(np.diff(p0)!=0.).mean()))
            y,tp = p.labels(end,days,names,h)
            evaluate(names,days,b==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = list(f.gains(days,tp,y,forecasts,[(k+'R','XP') for k in g.CHANNELS]))
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            for r in points['gains']:
                np.testing.assert_allclose(loss['XP']-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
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
            controls = ['B','XP','T','P','G',s+'K',s+'C']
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
    guard(618,check,618)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_feedback618.py'],check=True)
    data = {k:[] for k in ('ledger','weights','features','maturity','gains','groups')}
    data['support'] = support()
    fresh,old = experts()
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,source(f'{yr}-12-31'),fresh,data,buffer,extra)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=756:
        raise ValueError('count')
    parents = ('B','XP','T')
    pd.testing.assert_frame_equal(old[old.rule.isin(parents)].reset_index(drop=True),
        ledger[ledger.rule.isin(parents)].reset_index(drop=True),check_exact=True)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],10)
    files['storage.txt'] = ('features '+str(len(feat))+' '+sha256(feat).hexdigest()+'\n'
                            +'<f8 C '+str(len(stream))+' '+sha256(stream).hexdigest()+'\n').encode()
    files['source.txt'] = (ROOT/'early_616/storage.txt').read_bytes()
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
