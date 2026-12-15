"""К596. Fold-by-fold development only."""
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, path593 as f, bv558 as audit
from .screen591 import evaluate,metrics,source,ROOT,N,guard

DIR = ROOT/'early_593'


def candles(end,names,tag,points):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('scope')
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    raw,paths = {},{}
    for t in names:
        a = audit.read(t,end)
        ref = refs.loc[(end,t)]
        if len(a)!=ref.rows or audit.digest(a)!=ref.sha256 or a.timestamp.max().normalize()>pd.Timestamp(end):
            raise ValueError(t)
        raw[t] = a.timestamp.to_numpy(),a.close.to_numpy(float)
        paths[t] = f.features(*raw[t],t)
        dates,reason,z = paths[t]
        for d,code,x in zip(dates,reason,z):
            points.append(dict(branch=tag,ticker=t,day=str(d),reason=code,
                               **{f'x{j}':v for j,v in enumerate(x)}))
    return raw,paths


def truncated(raw,paths,day):
    out = {}
    for t,(time,prices) in raw.items():
        n = time.searchsorted(day)
        a,b = time[:n].copy(),prices[:n].copy()
        d,w,z = paths[t]
        j = d.searchsorted(day)
        # Recompute the entire two-session support after physically cutting bars.
        start = a.searchsorted(d[j-2])
        dd,ww,zz = f.features(a[start:],b[start:],t)
        assert len(dd)==2 and dd[-1]==d[j-1] and ww[-1]==w[j-1]
        np.testing.assert_array_equal(zz[-1],z[j-1])
        out[t] = d[:j].copy(),w[:j].copy(),z[:j].copy()
    return out


def effect(y,forecasts,contrast):
    sel = y>0
    q = {s:metrics(y,v)[0] for s,v in forecasts.items()}
    for rule in f.HYP:
        parent = 'T' if rule[-1]=='3' else 'R'
        ix = int(rule[-1])-1+3*(rule[0]=='D')
        active = contrast[:,:,ix]!=0.
        delta = (q[rule]-q[parent])/(N*sel.sum(axis=0))
        assert not delta[~active].any()
        yield dict(rule=rule,n=sel.sum(),use=(sel&active).sum(),
                   changed=(sel&(forecasts[rule]!=forecasts[parent])).sum(),
                   dq=delta.sum(),zero=delta[~active].sum())


def branch(tag,yr,buffer,all_rows):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    axis = axis[axis>=np.datetime64('2014-10-01')]
    candle_data,paths = candles(end,names,tag,all_rows['paths'])
    base,x,c,live = f.design(panel,axis,names,paths)
    blocks = list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        ids = np.where((axis>=cut)&(axis<=end_day))[0]
        dates = axis[ids]
        for j in (ids[0],ids[-1]):
            partial = panel.loc[panel.date<pd.Timestamp(axis[j])]
            table = truncated(candle_data,paths,axis[j])
            test = f.design(partial,axis[[j]],names,table)
            for k in ('B','t'):
                np.testing.assert_array_equal(test[0][k][0],base[k][j])
            for v,w in zip(test[1:],(x,c,live)):
                np.testing.assert_array_equal(v[0],w[j])
        use = axis<=end_day
        inputs = ({k:v[use] for k,v in base.items()},x[use],c[use],live[use])
        train = panel.loc[panel.date<pd.Timestamp(cut)]
        for h in (1,5,22):
            points = {k:[] for k in ('ledger','groups')}
            forecasts,points['params'],points['support'] = f.predict(
                train,axis[use],names,h,cut,inputs)
            hashes = {}
            for rule,matrix in forecasts.items():
                raw = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                buffer.write(raw)
                hashes[rule] = sha256(raw).hexdigest()
            y,tp = p.labels(panel.loc[panel.date<=pd.Timestamp(end_day)],dates,names,h)
            if (tp>end_day).any():
                raise ValueError('overlap')
            evaluate(names,dates,b==blocks[-1],y,forecasts,base['t'][ids],hashes,points)
            points['effect'] = list(effect(y,forecasts,c[ids]))
            for key,rows in points.items():
                all_rows[key].extend(dict(branch=tag,block=str(b),h=h,**row) for row in rows)
        print(tag,b,'frozen',flush=True)


def decision(results):
    v = results['ledger'].pivot(index=['branch','block','h'],columns='rule',values='loss')
    g = results['groups'].query("axis=='ticker'")
    rows = []
    for (branch,h),a in v.groupby(level=['branch','h']):
        outer = '2016' if branch=='full' else '2018'
        q = a.index.get_level_values('block')!=outer
        for s in '123':
            rule = 'L'+s
            parent = 'T' if s=='3' else 'R'
            win = a[rule]+1.e-10<a[['B',parent,'D'+s]].min(axis=1)
            tick = g[g.branch.eq(branch)&g.h.eq(h)].pivot(index='key',columns='rule',values='dq')
            count = ((tick[rule]-tick[parent])*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                             names=count,passed=good))
    return pd.DataFrame(rows)


def run(check):
    import io
    guard(591,check,593)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_path593.py'],check=True)
    data = {k:[] for k in ('ledger','support','effect','paths','groups','params')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=486:
        raise ValueError('count')
    ledger = result['ledger']
    prior = pd.read_csv(ROOT/'early_591/ledger.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(prior[prior.rule.eq('B')].reset_index(drop=True),
        ledger[ledger.rule.eq('B')].reset_index(drop=True),check_exact=True)
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    files['paths.csv.gz'] = gzip.compress(files.pop('paths.csv'),compresslevel=1,mtime=0)
    files['predictions.gz'] = gzip.compress(buffer.getvalue(),compresslevel=1,mtime=0)
    for name,payload in files.items():
        path = DIR/name
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(path)
        else:
            with path.open('xb') as f:
                f.write(payload)


if __name__=='__main__':
    run('--check' in sys.argv)
