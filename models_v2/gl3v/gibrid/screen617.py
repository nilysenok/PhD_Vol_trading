"""К619. One procedure for the three horizons. No evaluation data."""
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, shock617 as g
from .screen591 import metrics,source,ROOT,N,guard

DIR = ROOT/'early_617'


from .screen614 import evaluate,preflight,sufficient,validate


def second(rows):
    seen = {}
    out = []
    for r in rows:
        key = r['branch'],r['h']
        n = seen.get(key,0)
        out.append(dict(**r,level2=n,ok=int(n>=22 and r['available'])))
        seen[key] = n+r['ready']*r['available']
    return out


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(preflight(tag,yr,source(f'{yr}-12-31')))
    sufficient(rows)
    out = second(rows)
    converted = [dict(r,available=r['ok']) for r in out]
    print(pd.DataFrame(converted).groupby(['branch','h']).available.sum().to_dict(),flush=True)
    sufficient(converted)
    return out


def branch(tag,yr,buffer,all_rows,extra,joint):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    blocks = list(pd.period_range('2014Q4',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    archive = {h:[] for h in f.H}
    links = {h:[] for h in f.H}
    savings = {h:[] for h in f.H}
    for b in blocks:
        cut = np.datetime64(b.start_time,'D')
        end_day = np.datetime64(b.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end_day)]
        sub = panel.loc[panel.date<=pd.Timestamp(end_day)]
        inputs = p.query(sub,dates,names)
        key = dict(branch=tag,block=str(b))
        path = f.trajectory(sub,names,cut)
        _,bases = g.ref.features(path,dates)
        prefixes = {}
        for j in (0,-1):
            partial = sub.loc[sub.date<pd.Timestamp(dates[j])]
            test = p.query(partial,dates[[j]],names)
            short = f.trajectory(partial,names,cut)
            other = g.ref.features(short,dates[[j]])
            for col in ('B','t'):
                np.testing.assert_array_equal(test[col][0],inputs[col][j])
            np.testing.assert_array_equal(other[1][0],bases[j])
            prefixes[j] = partial,short
        for col,h in enumerate(f.H):
            xp = bases[:,:,col]
            times,x,log = g.query(sub,names,path,dates,cut,h+1)
            active = x[:,:,0]>0
            np.testing.assert_allclose(np.exp(log[active]),xp[active],rtol=1.e-13,atol=0.)
            for j,(past,short) in prefixes.items():
                chk = g.query(past,names,short,dates[[j]],cut,h+1)
                for small,big in zip(chk,(times,x,log)):
                    np.testing.assert_array_equal(small[0],big[j])
            raw = np.ascontiguousarray(x,dtype='<f8').tobytes()
            extra.write(raw)
            all_rows['features'].append(dict(**key,h=h,days=len(dates),sha256=sha256(raw).hexdigest()))
            for d,t in zip(dates,times):
                all_rows['dates'].append(dict(**key,h=h,s=str(d),u=str(t)))
            if b!=blocks[0]:
                points = {k:[] for k in ('ledger','groups','counts')}
                coef,config = g.direct(archive[h],links[h],cut)
                w,state = g.state(savings[h],cut)
                points['params'] = [dict(**config,**state)]
                points['weights'] = [dict(rule=r,market=weights[0],personal=weights[1]) for r,weights in w.items()]
                forecasts,points['counts'] = g.issue(x,xp,inputs['B'],coef,w,names)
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
                pairs = [(r,'XP') for r in ('CR','LR','DR')]
                points['gains'] = list(f.gains(dates,tp,y,forecasts,pairs))
                lookup = {row['rule']:row['loss'] for row in points['ledger']}
                for row,(r,parent) in zip(points['gains'],pairs):
                    np.testing.assert_allclose(lookup[parent]-lookup[r],row['gain'],rtol=1.e-10,atol=1.e-11)
                hist,err = g.saving(dates,x,y,tp,forecasts,names)
                points['params'][0]['interaction_error'] = err
                if b!=blocks[-1]:
                    savings[h].append(hist)
                for k,rows in points.items():
                    all_rows[k].extend(dict(**key,h=h,**row) for row in rows)
            if b!=blocks[-1]:
                a = g.past(sub,names,dates,h,xp,x)
                t,origin,targets = g.transition(sub,names,path,dates,cut,h+1,x,log)
                if (t>end_day).any() or (t<cut).any():
                    raise ValueError('transition dates')
                links[h].append(t)
                paired = np.ascontiguousarray(targets,dtype='<f8').tobytes()
                joint.write(paired)
                all_rows['pairs'].append(dict(**key,h=h,days=len(t),sha256=sha256(paired).hexdigest()))
                archive[h].append(a)
                if (a[2]>end_day).any() or (a[1]<cut).any():
                    raise ValueError('calendar')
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
            controls = ['B','XP','M','I','T','F','P','U',s+'K']
            r = s+'R'
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def run(check,export=False,features=False,pairs=False):
    if export and not check:
        raise ValueError('requires --check')
    import io
    guard(615,check,617)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_shock617.py'],check=True)
    data = {k:[] for k in ('ledger','counts','gains','groups','params','dates','features','pairs','weights')}
    data['support'] = support()
    buffer,extra,joint = io.BytesIO(),io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data,extra,joint)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=810:
        raise ValueError('count')
    ledger = result['ledger']
    for r in result['support'].itertuples():
        t = result['params']
        subset = t.loc[(t.branch==r.branch)&(t.block==r.block)&(t.h==r.h)]
        if not len(subset) or not subset.dates.eq(r.training).all() or not subset.transitions.eq(r.transitions).all() or not subset.n.eq(r.level2).all():
            raise ValueError('support vs actual')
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
    stream,feat = buffer.getbuffer(),extra.getbuffer()
    validate(stream,ledger)
    validate(feat,result['features'],7)
    link = joint.getbuffer()
    validate(link,result['pairs'],14)
    files['storage.txt'] = ('features '+str(len(feat))+' '+sha256(feat).hexdigest()+'\n'
                            +'pairs '+str(len(link))+' '+sha256(link).hexdigest()+'\n'
                            +'<f8 C '+str(len(stream))+' '+sha256(stream).hexdigest()+'\n').encode()
    refdir = ROOT/'early_616'
    old = pd.read_csv(refdir/'ledger.csv',float_precision='round_trip')
    for key in g.RULES[:8]:
        a = old[old.rule.eq(key)].reset_index(drop=True).copy()
        a['rule'] = key
        pd.testing.assert_frame_equal(a,ledger[ledger.rule.eq(key)].reset_index(drop=True),check_exact=True)
    prior_params = pd.read_csv(refdir/'params.csv',float_precision='round_trip',keep_default_na=False)
    pd.testing.assert_frame_equal(prior_params,result['params'][prior_params.columns],check_exact=True)
    links = []
    for name in ('dates.csv','features.csv','pairs.csv'):
        if (refdir/name).read_bytes()!=files[name]:
            raise ValueError('input changed: '+name)
        links.append(name+' '+sha256(files[name]).hexdigest())
    files['source.txt'] = ('early_616\n'+'\n'.join(links)+'\n').encode()
    for name,payload in files.items():
        path = DIR/name
        if check:
            if path.read_bytes()!=payload:
                raise ValueError(path)
        else:
            with path.open('xb') as f:
                f.write(payload)
    if export:
        return feat if features else link if pairs else stream


if __name__=='__main__':
    if '--stream' in sys.argv or '--features' in sys.argv:
        import os
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run('--check' in sys.argv,True,'--features' in sys.argv,'--pairs' in sys.argv))
    else:
        run('--check' in sys.argv)
