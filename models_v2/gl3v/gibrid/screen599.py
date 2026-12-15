"""К602. One procedure for the three horizons. No evaluation data."""
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, graph599 as g
from .screen591 import metrics,source,ROOT,N,guard

DIR = ROOT/'early_599'


def evaluate(names,axis,year,y,forecasts,t,hashes,out):
    base = metrics(y,forecasts['B'])[0]
    ok = y>0.
    for rule,v in forecasts.items():
        q,values = metrics(y,v)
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
    grid = f.read(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    blocks = list(pd.period_range('2014Q4',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    archive = {h:[] for h in f.H}
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end_day)]
        sub = panel.loc[panel.date<=pd.Timestamp(end_day)]
        inputs = p.query(sub,dates,names)
        key = dict(branch=tag,block=str(b))
        path = f.trajectory(sub,names,cut)
        x,masks,bases = f.predictors(path,dates,grid)
        for j in (0,-1):
            partial = sub.loc[sub.date<pd.Timestamp(dates[j])]
            test = p.query(partial,dates[[j]],names)
            other = f.predictors(f.trajectory(partial,names,cut),dates[[j]],
                {u:row for u,row in grid.items() if u<dates[j]})
            for col in ('B','t'):
                np.testing.assert_array_equal(test[col][0],inputs[col][j])
            for new,ref in zip(other,(x,masks,bases)):
                np.testing.assert_array_equal(new[0],ref[j])
        for j,d in enumerate(dates):
            for i,t in enumerate(names):
                all_rows['inputs'].append(dict(**key,day=str(d),ticker=t,mask=masks[j,i],
                    **{f'x{a}':v for a,v in enumerate(x[j,i])}))
        for col,h in enumerate(f.H):
            xp = bases[:,:,col]
            if b!=blocks[0]:
                points = {k:[] for k in ('ledger','groups','counts')}
                params,points['params'],points['edges'],points['graph'] = g.estimate(archive[h],names,cut)
                forecasts = g.issue(x,xp,inputs['B'],params)
                hashes = {}
                for rule,matrix in forecasts.items():
                    raw = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                    buffer.write(raw)
                    hashes[rule] = sha256(raw).hexdigest()
                    if rule not in ('XP','B'):
                        counts = (abs(matrix-xp)>1.e-14+1.e-10*abs(xp)).sum(axis=0)
                        points['counts'].extend(dict(ticker=t,rule=rule,changed=n) for t,n in zip(names,counts))
                y,tp,rev = f.labels(path,sub,names,dates,h)
                if (tp>end_day).any():
                    raise ValueError('overlap')
                evaluate(names,dates,b==blocks[-1],y,forecasts,inputs['t'],hashes,points)
                points['gains'] = list(f.gains(dates,tp,y,forecasts,[('I','O'),('A','G'),('J','G')]))
                lookup = {row['rule']:row['loss'] for row in points['ledger']}
                for row in points['gains']:
                    np.testing.assert_allclose(lookup['O' if row['signal']=='I' else 'G']-lookup[row['signal']],
                        row['gain'],rtol=1.e-10,atol=1.e-11)
                for k,rows in points.items():
                    all_rows[k].extend(dict(**key,h=h,**row) for row in rows)
            if b!=blocks[-1]:
                archive[h].append(g.archive(sub,names,dates,h,path,x,xp))
        print(tag,b,'frozen',flush=True)


def decision(results):
    ix = ['branch','block','h']
    v = results['ledger'].pivot(index=ix,columns='rule',values='loss')
    g = results['groups'].query("axis=='ticker'")
    rows = []
    for (branch,h),a in v.groupby(level=['branch','h']):
        outer = '2016' if branch=='full' else '2018'
        q = a.index.get_level_values('block')!=outer
        for s in 'IAJ':
            rule = s
            controls = ['B','XP']+dict(I=['O','P','I0'],A=['I','G','A0','D'],J=['I','G','J0','N'])[s]
            win = a[rule]+1.e-10<a[controls].min(axis=1)
            tick = g[g.branch.eq(branch)&g.h.eq(h)].pivot(index='key',columns='rule',values='dq')
            count = ((tick[rule]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                             names=count,passed=good))
    return pd.DataFrame(rows)


def run(check):
    import io
    guard(597,check,599)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_option597.py','tests/gl3v_gibrid/test_graph599.py'],check=True)
    data = {k:[] for k in ('ledger','counts','gains','inputs','groups','params','edges','graph')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=756:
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
    for label in ('inputs',):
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
