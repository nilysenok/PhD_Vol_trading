"""К594. Development folds only. No path for evaluation periods."""
from functools import lru_cache
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p,bv558 as audit
from .round_batch import guard
from .early_register552 import ROOT

DIR = ROOT/'early_591'
N = p.N


@lru_cache(maxsize=2)
def source(end):
    if end not in ('2016-12-31','2018-12-31'):
        raise ValueError('development only')
    x = audit.matrix(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    for t,g in x.groupby('ticker'):
        if audit.digest(g)!=refs.loc[(end,t),'source_sha']:
            raise ValueError('source')
    return x[["ticker","date","rv","jump"]]


def study(data,axis,names,h,cut,block,store):
    early = axis<cut
    q = {s:v[early] for s,v in data.items()}
    y,o,tp = p.training(block,axis[early],names,h,cut,q)
    target = {s:v[~early] for s,v in data.items()}
    b = target['B']
    predictions = {'B':b}
    counts = o.sum(axis=1)
    incident = o*np.maximum(0,counts-1)[:,None]
    pairs = int(incident.sum())//2
    for i,t in enumerate(names):
        wt = incident[:,i]
        same = (o&(tp==tp[:,i,None])).sum(axis=1)
        shift = int(((counts-same)*o[:,i]).sum())
        a = o[:,i]
        store['support'].append(dict(ticker=t,n=a.sum(),partners=(wt>0).sum(),pairs=wt.sum(),
            shift=shift,avg=y[a,i].mean() if a.any() else np.nan,
            weighted=(wt*y[:,i]).sum()/wt.sum() if wt.sum() else np.nan))
    for m in p.METHODS:
        for s in p.S:
            w,grad = p.solve(y,o,q[s],m,s!='O')
            f = p.score(w,target[s])
            forecasts = p.allocate(b,target['t']>=0,f)
            for k,v in zip('FV',forecasts):
                predictions[m+s+k] = v
            store['params'].append(dict(method=m,signal=s,grad=grad,pairs=pairs,labels=o.sum(),
                b=w[-1] if s!='O' else 0.,**{f'a{i}':w[i] for i in range(N)},
                **{f'd{i}':w[N+i] if s!='O' else 0. for i in range(N)}))
    return predictions


def metrics(y,forecast):
    ok = y>0.
    n = ok.sum(axis=0)
    if not n.min():
        raise ValueError('uncovered ticker')
    r = np.divide(y,forecast,out=np.ones_like(y),where=ok)
    q = r-np.log(r)-1
    e = np.where(ok,y-forecast,0.)
    return q,dict(loss=(q.sum(axis=0)/n).mean(),rmse=np.sqrt((e**2).sum(axis=0)/n).mean(),
                  mae=(abs(e).sum(axis=0)/n).mean(),n=ok.sum(),zeros=(y==0.).sum())


def evaluate(names,axis,year,y,forecasts,t,hashes,out):
    base = metrics(y,forecasts['B'])[0]
    ok = y>0.
    for rule,v in forecasts.items():
        q,values = metrics(y,v)
        if rule.endswith('V'):
            f = forecasts[rule[:-1]+'F']
            z = f/v
            np.testing.assert_allclose((q-metrics(y,f)[0])[ok],
                ((z-1)*y/f-np.log(z))[ok],rtol=1.e-10,atol=1.e-11)
        out['ledger'].append(dict(rule=rule,**values,days=len(axis),sha256=hashes[rule]))
        if year:
            delta = (q-base)/(N*ok.sum(axis=0))
            month = axis.astype('datetime64[M]').astype(str)
            for label,keys in [('ticker',np.asarray(names)),('month',month[:,None]),('t',t)]:
                for key in np.unique(keys):
                    sel = ok&(keys==key)
                    if sel.any():
                        out['groups'].append(dict(rule=rule,axis=label,key=key,n=sel.sum(),dq=delta[sel].sum()))


def branch(tag,yr,buffer,all_rows):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    axis = axis[axis>=np.datetime64('2014-10-01')]
    inputs = p.query(panel,axis,names)
    blocks = list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        ids = np.where((axis>=cut)&(axis<=end_day))[0]
        for j in (ids[0],ids[-1]):
            test = p.query(panel.loc[panel.date<pd.Timestamp(axis[j])],axis[[j]],names)
            for col in inputs:
                np.testing.assert_array_equal(test[col][0],inputs[col][j])
        used = axis<=end_day
        data = {s:v[used] for s,v in inputs.items()}
        for h in (1,5,22):
            points = {k:[] for k in all_rows}
            training = panel.loc[panel.date<pd.Timestamp(cut)]
            forecasts = study(data,axis[used],names,h,cut,training,points)
            assert tuple(forecasts)==p.RULES
            hashes = {}
            for rule,matrix in forecasts.items():
                raw = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                buffer.write(raw)
                hashes[rule] = sha256(raw).hexdigest()
            y,tp = p.labels(panel.loc[panel.date<=pd.Timestamp(end_day)],axis[ids],names,h)
            if (tp>end_day).any():
                raise ValueError('overlap')
            evaluate(names,axis[ids],b==blocks[-1],y,forecasts,inputs['t'][ids],hashes,points)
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
        for s in 'ACJ':
            rule = 'P'+s+'V'
            win = a[rule]+1.e-10<a[['B','POV','M'+s+'V','E'+s+'V']].min(axis=1)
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
    guard(591,check,591)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_pair591.py'],check=True)
    data = {k:[] for k in ('ledger','support','groups','params')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=1350:
        raise ValueError('count')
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
