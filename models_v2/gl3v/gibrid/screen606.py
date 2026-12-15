"""К609. One procedure for the three horizons. No evaluation data."""
import gzip
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, link606 as g
from .screen591 import metrics,source,ROOT,N,guard

DIR = ROOT/'early_606'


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
        _,bases = g.ref.features(path,dates)
        x,masks = g.inputs(sub,names,dates)
        for j in (0,-1):
            partial = sub.loc[sub.date<pd.Timestamp(dates[j])]
            test = p.query(partial,dates[[j]],names)
            other = g.ref.features(f.trajectory(partial,names,cut),dates[[j]])
            for col in ('B','t'):
                np.testing.assert_array_equal(test[col][0],inputs[col][j])
            for new,ref in zip((other[1],)+g.inputs(partial,names,dates[[j]]),(bases,x,masks)):
                np.testing.assert_array_equal(new[0],ref[j])
        for j,d in enumerate(dates):
            for i,t in enumerate(names):
                all_rows['inputs'].append(dict(**key,day=str(d),ticker=t,mask=masks[j,i],
                    eM=x[j,i,0,0],eJ=x[j,i,0,1],eW=x[j,i,0,2],M=x[j,i,1,0],J=x[j,i,1,1],W=x[j,i,1,2]))
        for col,h in enumerate(f.H):
            xp = bases[:,:,col]
            if b!=blocks[0]:
                points = {k:[] for k in ('ledger','groups','counts')}
                params,points['params'] = g.estimate(archive[h],names,cut)
                forecasts,points['counts'] = g.issue(x,xp,inputs['B'],params,names)
                hashes = {}
                for rule,matrix in forecasts.items():
                    raw = np.ascontiguousarray(matrix,dtype='<f8').tobytes()
                    buffer.write(raw)
                    hashes[rule] = sha256(raw).hexdigest()
                assert tuple(forecasts)==g.RULES
                y,tp = p.labels(sub,dates,names,h)
                if (tp>end_day).any():
                    raise ValueError('overlap')
                evaluate(names,dates,b==blocks[-1],y,forecasts,inputs['t'],hashes,points)
                pairs = [(r,'XP') for r in ('FR','RR','LR')]
                points['gains'] = list(f.gains(dates,tp,y,forecasts,pairs))
                lookup = {row['rule']:row['loss'] for row in points['ledger']}
                for row,(r,parent) in zip(points['gains'],pairs):
                    np.testing.assert_allclose(lookup[parent]-lookup[r],row['gain'],rtol=1.e-10,atol=1.e-11)
                for k,rows in points.items():
                    all_rows[k].extend(dict(**key,h=h,**row) for row in rows)
            if b!=blocks[-1]:
                a = g.past(sub,names,dates,h,inputs['B'],xp,x)
                study = g.midpoint(a,path,sub,names,h)
                archive[h].append(study)
                who,tp,r,code = a
                if (tp>end_day).any() or (tp<=cut).any():
                    raise ValueError('calendar')
                for i,v,z,k,s,w,yw,bmid,hit in zip(*study):
                    all_rows['middle'].append(dict(**key,h=h,v=str(v),ticker=names[i],s=str(s),w=str(w),
                        y=yw,f=bmid,H=hit,D=int(z>1.)))
                    all_rows['past'].append(dict(**key,h=h,v=str(v),ticker=names[i],z=z,k=k))
        print(tag,b,'frozen',flush=True)


def decision(results):
    ix = ['branch','block','h']
    v = results['ledger'].pivot(index=ix,columns='rule',values='loss')
    g = results['groups'].query("axis=='ticker'")
    rows = []
    for (branch,h),a in v.groupby(level=['branch','h']):
        outer = '2016' if branch=='full' else '2018'
        q = a.index.get_level_values('block')!=outer
        tick = g[g.branch.eq(branch)&g.h.eq(h)].pivot(index='key',columns='rule',values='dq')
        for s in 'FRL':
            controls = ['B','XP']+[s+label for label in 'ANCGZE']
            r = s+'R'
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check):
    import io
    guard(606,check,606)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_link606.py'],check=True)
    data = {k:[] for k in ('ledger','counts','gains','inputs','groups','params','past','middle')}
    buffer = io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=1242:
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
    import hashlib
    archive = ROOT/'early_605'
    old = pd.read_csv(archive/'ledger.csv')
    now = {}
    mem = buffer.getbuffer()
    cur = 0
    for t in ledger.itertuples():
        size = t.days*N*8
        now[t.branch,t.block,t.h,t.rule] = mem[cur:cur+size]
        cur += size
    assert cur==len(mem)
    with gzip.open(archive/'predictions.gz') as prev:
        for t in old.itertuples():
            chunk = prev.read(t.days*N*8)
            if hashlib.sha256(chunk).hexdigest()!=t.sha256:
                raise ValueError('prior archive')
            if t.rule in ('FA','RA','LA'):
                prior_key = (t.branch,t.block,t.h,t.rule)
                np.testing.assert_allclose(np.frombuffer(now[prior_key],dtype='<f8'),
                    np.frombuffer(chunk,dtype='<f8'),rtol=1.e-10,atol=1.e-14)
    print(result['decision'])
    DIR.mkdir(exist_ok=True)
    files = {f'{k}.csv':v.to_csv(index=False).encode() for k,v in result.items()}
    for label in ('inputs','past','middle'):
        files[label+'.csv.gz'] = gzip.compress(files.pop(label+'.csv'),compresslevel=1,mtime=0)
    for label in ('past.csv.gz','inputs.csv.gz','middle.csv.gz'):
        if files[label]!=(ROOT/'early_605'/label).read_bytes():
            raise ValueError('history mismatch')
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
