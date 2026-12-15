"""К595. One procedure for the three horizons. No evaluation data."""
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, state592 as f
from .screen591 import evaluate,source,ROOT,N,guard

DIR = ROOT/'early_592'


def record(res,dates,names,common,data):
    state,v,ready,(stats,pars,rate,start) = res
    for i,name in enumerate(names):
        keys = dict(**common,ticker=name)
        row = dict(**keys,start=start[i],rate=rate[i])
        for lag,(n,m,d) in zip(f.LAGS,stats[i]):
            row.update({f'n{lag}':int(n),f'm{lag}':int(m),f'd{lag}':d})
        for group,theta in zip('GIP',pars[i]):
            row.update({k+group:a for k,a in zip('qve',theta)})
        data['params'].append(row)
        for k,rule in enumerate(f.RULES):
            for j in (0,-1):
                data['states'].append(dict(**keys,rule=rule,day=str(dates[j]),
                    **dict(zip(('l','z','ll','lz','zz'),state[:,j,i,k]))))


def branch(tag,yr,buffer,all_rows):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    blocks = list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end_day)]
        inputs = p.query(panel,dates,names)
        res = f.filter_block(panel,names,cut,dates)
        record(res,dates,names,dict(branch=tag,block=str(b)),all_rows)
        for j in (0,-1):
            partial = panel.loc[panel.date<pd.Timestamp(dates[j])]
            test = p.query(partial,dates[[j]],names)
            other = f.filter_block(partial,names,cut,dates[[j]])
            for col in ('B','t'):
                np.testing.assert_array_equal(test[col][0],inputs[col][j])
            for h in (1,5,22):
                for rule,x in f.predict(other,test['B'],h).items():
                    ref = f.predict(res,inputs['B'],h)[rule][j]
                    np.testing.assert_allclose(x[0],ref,rtol=1.e-10,atol=1.e-14)
        for h in (1,5,22):
            points = {k:[] for k in ('ledger','groups')}
            forecasts = f.predict(res,inputs['B'],h)
            hashes = {}
            for rule,matrix in forecasts.items():
                raw = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                buffer.write(raw)
                hashes[rule] = sha256(raw).hexdigest()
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
        for s,tests in dict(L=[('XP','ZP'),('LP','S')],Z=[('XP','LP'),('ZP','S')],
                            P=[('XP','XG'),('XP','XI')]).items():
            rule = 'XP'
            win = a.XP+1.e-10<a.B
            for src,dst in tests:
                win &= a[src]+1.e-10<a[dst]
            tick = g[g.branch.eq(branch)&g.h.eq(h)&g.rule.eq(rule)]
            if len(tick)!=17:
                raise ValueError('tickers')
            count = (tick.dq*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                             names=count,passed=good))
    return pd.DataFrame(rows)


def run(check):
    import io
    guard(591,check,592)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_state592.py'],check=True)
    data = {k:[] for k in ('ledger','states','groups','params')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=594:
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
