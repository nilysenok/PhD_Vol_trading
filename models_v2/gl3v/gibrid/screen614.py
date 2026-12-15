"""К617. One procedure for the three horizons. No evaluation data."""
from hashlib import sha256
import subprocess
import sys
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, joint614 as g
from .screen591 import metrics,source,ROOT,N,guard

DIR = ROOT/'early_614'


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


def preflight(tag,yr,panel):
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    train = {h:0 for h in f.H}
    transitions = 0
    for b in pd.period_range('2014Q4',f'{yr-1}Q4',freq='Q'):
        beg,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        ready,links = g.calendar(panel,names,dates,beg)
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = ready[:,None]&np.isfinite(y)&(y>=0.)&~np.isnat(v)
            mask &= ~((v==g.BREAK)&(np.asarray(names)=='IRAO'))
            active = int((mask&(y>0)).any(axis=1).sum())
            if b.year>=2015:
                yield dict(branch=tag,block=str(b),h=h,training=train[h],
                           ready=active,transitions=transitions,available=int(min(train[h],transitions)>=22 and active>0))
            train[h] += int(mask.any(axis=1).sum())
        transitions += int(links.sum())


def sufficient(rows):
    v = pd.DataFrame(rows).groupby(['branch','h']).available.sum()
    if any(v.get((tag,h),0)<n for tag,n in [('full',3),('T2019',9)] for h in f.H):
        raise ValueError('support')


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(preflight(tag,yr,source(f'{yr}-12-31')))
    print(pd.DataFrame(rows).groupby(['branch','h']).available.sum().to_dict(),flush=True)
    sufficient(rows)
    return rows


def branch(tag,yr,buffer,all_rows,extra,joint):
    end = f'{yr}-12-31'
    panel = source(end)
    names = sorted(panel.ticker.unique())
    axis = np.unique(panel.date.to_numpy('datetime64[D]'))
    blocks = list(pd.period_range('2014Q4',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
    archive = {h:[] for h in f.H}
    links = {h:[] for h in f.H}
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
                params,points['params'] = g.fit(archive[h],links[h],cut)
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
                pairs = [(r,'XP') for r in ('JR','MR','IR')]
                points['gains'] = list(f.gains(dates,tp,y,forecasts,pairs))
                lookup = {row['rule']:row['loss'] for row in points['ledger']}
                for row,(r,parent) in zip(points['gains'],pairs):
                    np.testing.assert_allclose(lookup[parent]-lookup[r],row['gain'],rtol=1.e-10,atol=1.e-11)
                for k,rows in points.items():
                    all_rows[k].extend(dict(**key,h=h,**row) for row in rows)
            if b!=blocks[-1]:
                a = g.past(sub,names,dates,h,xp,x)
                t,origin,targets = g.transition(sub,names,path,dates,cut,h+1,x,log)
                if (t>end_day).any() or (t<cut).any():
                    raise ValueError('transition dates')
                links[h].append((t,origin,targets))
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
            controls = ['B','XP','Y']+[s+label for label in 'FUOZ']
            r = s+'R'
            win = a[r]+1.e-10<a[controls].min(axis=1)
            count = ((tick[r]-tick.XP)*N < -1.e-10).sum()
            good = win[~q].item() and win[q].sum()*4>=q.sum()*3 and count>=9
            rows.append(dict(branch=branch,h=h,signal=s,wins=win[q].sum(),outer=win[~q].item(),
                names=count,passed=good))
    return pd.DataFrame(rows)


def validate(stream,ledger,width=1):
    offset = 0
    for row in ledger.itertuples():
        last = offset+row.days*N*8*width
        if last>len(stream) or sha256(stream[offset:last]).hexdigest()!=row.sha256:
            raise ValueError('stream hash')
        offset = last
    if offset!=len(stream) or offset==0:
        raise ValueError('stream size')


def run(check,export=False,features=False,pairs=False):
    if export and not check:
        raise ValueError('requires --check')
    import io
    guard(612,check,614)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_joint614.py'],check=True)
    data = {k:[] for k in ('ledger','counts','gains','groups','params','dates','features','pairs')}
    data['support'] = support()
    buffer,extra,joint = io.BytesIO(),io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        branch(tag,yr,buffer,data,extra,joint)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    if len(result['ledger'])!=972:
        raise ValueError('count')
    ledger = result['ledger']
    for r in result['support'].itertuples():
        t = result['params']
        subset = t.loc[(t.branch==r.branch)&(t.block==r.block)&(t.h==r.h)]
        if not len(subset) or not subset.dates.eq(r.training).all() or not subset.transitions.eq(r.transitions).all():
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
    if '--stream' in sys.argv or '--features' in sys.argv or '--pairs' in sys.argv:
        import os
        with os.fdopen(os.dup(1),'wb') as out:
            os.dup2(2,1)
            out.write(run('--check' in sys.argv,True,'--features' in sys.argv,'--pairs' in sys.argv))
    else:
        run('--check' in sys.argv)
