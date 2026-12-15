"""К598. One procedure for the three horizons. No evaluation data."""
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, daily595 as f, bv558 as audit
from .screen591 import evaluate,source,ROOT,N,guard

DIR = ROOT/'early_595'


def prefix(raw,name,d):
    t,prices = raw[name]
    n = t.searchsorted(d)
    if n==0:
        return np.full(6,-1,dtype=int)
    dates = t[:n].astype('datetime64[D]')
    begin = np.unique(dates,return_index=True)[1]
    j = begin[max(0,len(begin)-6)]
    return f.series(t[j:n].copy(),prices[j:n].copy(),name)[1][-1]


def candles(panel,names,end,tag,points):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('scope')
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    raw,flags = {},{}
    for t in names:
        a = audit.read(t,end)
        ref = refs.loc[(end,t)]
        if len(a)!=ref.rows or audit.digest(a)!=ref.sha256 or a.timestamp.max().normalize()>pd.Timestamp(end):
            raise ValueError(t)
        raw[t] = a.timestamp.to_numpy(),a.close.to_numpy(float)
        dates,bits,ratios,meta = f.series(*raw[t],t)
        flags[t] = bits[:-1]
        np.testing.assert_array_equal(dates,panel[panel.ticker.eq(t)].date.to_numpy('datetime64[D]'))
        for d,code,x,(n,gaps,nz) in zip(dates,bits,ratios,meta):
            points.append(dict(branch=tag,ticker=t,day=str(d),steps=n,gaps=gaps,nz=nz,
                               **{f'x{j}':float(v) if v is not None else np.nan for j,v in enumerate(x)},
                               **{f'b{j}':v for j,v in enumerate(code)}))
    return raw,flags


def branch(tag,yr,buffer,all_rows):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    blocks = list(pd.period_range('2014Q4',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    raw,flags = candles(panel,names,end,tag,all_rows['paths'])
    archive = {t:np.empty((0,2)) for t in names}
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end_day)]
        inputs = p.query(panel,dates,names)
        key = dict(branch=tag,block=str(b))
        initial = f.initial(panel,names,cut)
        res = f.runblock(panel,names,cut,end_day,dates,archive,flags,initial)
        for t,days in zip(names,res[-1]):
            for d in (days[0],days[-1]):
                j = panel.loc[panel.ticker.eq(t),'date'].to_numpy('datetime64[D]').searchsorted(d)
                np.testing.assert_array_equal(flags[t][j],prefix(raw,t,d))
        if b!=blocks[0]:
            all_rows['params'].extend(dict(**key,**row) for row in res[2])
            for j in (0,-1):
                day = dates[j]
                partial = panel.loc[panel.date<pd.Timestamp(day)]
                test = p.query(partial,dates[[j]],names)
                narrow = {t:flags[t][:n].copy() for t,n in partial.groupby('ticker').size().items()}
                other = f.runblock(partial,names,cut,day,dates[[j]],archive,narrow,
                                   f.initial(partial,names,cut))
                for col in ('B','t'):
                    np.testing.assert_array_equal(test[col][0],inputs[col][j])
                for h in (1,5,22):
                    for rule,x in f.forecasts(other,test['B'],h).items():
                        ref = f.forecasts(res,inputs['B'],h)[rule][j]
                        np.testing.assert_allclose(x[0],ref,rtol=1.e-10,atol=1.e-14)
        if b!=blocks[-1]:
            for t,days in zip(names,res[-1]):
                history = res[3][t]
                if not (days<=end_day).all():
                    raise ValueError('maturity')
                archive[t] = np.concatenate((archive[t],history[:,3:]))
                for d,z in zip(days,history):
                    all_rows['prior'].append(dict(**key,ticker=t,day=str(d),
                        **dict(zip(('a','V','F','r','Z'),z))))
        if b==blocks[0]:
            continue
        for h in (1,5,22):
            points = {k:[] for k in ('ledger','groups','counts')}
            forecasts = f.forecasts(res,inputs['B'],h)
            for i,t in enumerate(names):
                ref = forecasts['XP'][:,i]
                for j,rule in enumerate(f.RULES):
                    changed = abs(forecasts[rule][:,i]-ref)>1.e-14+1.e-10*abs(ref)
                    points['counts'].append(dict(ticker=t,rule=rule,
                        updates=(res[4][:,i,j]!=1.).sum(),changed=changed.sum()))
            hashes = {}
            for rule,matrix in forecasts.items():
                payload = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                buffer.write(payload)
                hashes[rule] = sha256(payload).hexdigest()
            y,tp = p.labels(panel.loc[panel.date<=pd.Timestamp(end_day)],dates,names,h)
            if (tp>end_day).any():
                raise ValueError('overlap')
            evaluate(names,dates,b==blocks[-1],y,forecasts,inputs['t'],hashes,points)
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
        for s in f.SIGNALS:
            controls = (s+'D',s+'F')
            rule = s
            win = a[rule]+1.e-10<a[['B','XP',*controls]].min(axis=1)
            tick = g[g.branch.eq(branch)&g.h.eq(h)].pivot(index='key',columns='rule',values='dq')
            count = ((tick[rule]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                             names=count,passed=good))
    return pd.DataFrame(rows)


def run(check):
    import io
    guard(594,check,595)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_daily595.py'],check=True)
    data = {k:[] for k in ('ledger','counts','prior','paths','groups','params')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=594:
        raise ValueError('count')
    ledger = result['ledger']
    prior = pd.read_csv(ROOT/'early_592/ledger.csv',float_precision='round_trip')
    pd.testing.assert_frame_equal(prior[prior.rule.eq('B')].reset_index(drop=True),
        ledger[ledger.rule.eq('B')].reset_index(drop=True),check_exact=True)
    xp = prior[prior.rule.eq('XP')].reset_index(drop=True)
    ours = ledger[ledger.rule.eq('XP')].reset_index(drop=True)
    pd.testing.assert_frame_equal(xp.drop(columns='sha256'),ours.drop(columns='sha256'),
                                  rtol=1.e-10,atol=1.e-11)
    print('XP equal SHA',int(xp.sha256.eq(ours.sha256).sum()))
    twin = ledger[ledger.block.str.startswith('2015Q')]
    assert twin.groupby(['block','h','rule']).sha256.nunique().eq(1).all()
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    for label in ('paths','prior'):
        files[label+'.csv.gz'] = gzip.compress(files.pop(label+'.csv'),compresslevel=1,mtime=0)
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
