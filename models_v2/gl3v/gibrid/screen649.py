"""К652. Edges and market structure on early panels."""
import sys
import io
import subprocess
from hashlib import sha256
import numpy as np
import pandas as pd
from . import pair591 as p, option597 as f, queue649 as g
from .screen591 import ROOT,guard,N
from .screen614 import evaluate,preflight,sufficient,validate
from . import screen618 as prior, cache621

DIR = ROOT/'early_649'


def blocks(yr):
    return list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]



def extract(axis,raw,days,cut):
    features,aligned,net = g.signals(axis,raw,days,cut)
    for n in (1,len(days)):
        stop = axis.searchsorted(days[n-1])
        first,prev,old = g.signals(axis[:stop],raw[:stop],days[:n],cut)
        np.testing.assert_array_equal(features[:n],first)
        np.testing.assert_array_equal(aligned[:n],prev)
        np.testing.assert_array_equal(net,old)
    return features,aligned,net


def timed_support(tag,yr,panel,axis,raw):
    old = prior.timed_support(tag,yr,panel)
    names = sorted(panel.ticker.unique())
    archive = {h:[] for h in f.H}
    rows = []
    for period in blocks(yr):
        beg,end = np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        dates = axis[(axis>=beg)&(axis<=end)]
        x,_,_ = extract(axis,raw,dates,beg)
        if str(period)==str(yr):
            continue
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        for h in f.H:
            y,v = p.labels(sub,dates,names,h)
            mask = g.admissible(names,y,v)
            data = g.merged(archive[h],beg)
            for j,key in enumerate(g.CHANNELS):
                base = next(r for r in old if r['h']==h and r['block']==str(period))
                m = int((mask&(y>0)&g.ready(x,j)).sum(axis=0).min())
                info = {}
                supported = m>0
                ix0 = 26+12*j
                for mode in g.MODES:
                    ix,n,_,vary,_,count,_ = g.prepare(data,j,mode)
                    info['days'+mode] = count
                    info['min'+mode] = int((n*vary).min())
                    supported &= count>=22 and info['min'+mode]>0
                    if mode!='R':
                        z = data[4][g.ready(data[4],j)]
                        distinct = (abs(z[:,ix0]-z[:,ix])>1.e-12).any()
                        info['different'+mode] = int(distinct)
                        cosine = g.cosine(g.contrast(data,j,'R'),g.contrast(data,j,mode))
                        info['cosine'+mode] = cosine
                        supported &= distinct and cosine<1.-1.e-12
                gu = (abs(z[:,ix0+3]-z[:,ix0+4])>1.e-12).any()
                cos = g.cosine(g.contrast(data,j,'G'),g.contrast(data,j,'U'))
                info.update(differentGU=int(gu),cosineGU=cos)
                supported &= gu and cos<1.-1.e-12
                rows.append(dict(base,signal=key,personal=m,**info,active=int(supported)))
            archive[h].append(g.sample(names,dates,x,y,v))
    return rows


def support():
    rows = []
    for tag,yr in [('full',2016),('T2019',2018)]:
        rows.extend(timed_support(tag,yr,*g.panel_data(f'{yr}-12-31')))
    return rows


def viable(rows):
    for test in ('available','eligible','active'):
        for k in g.CHANNELS:
            sufficient([dict(r,available=r[test]) for r in rows if r['signal']==k])


def pack(buffer,v):
    raw = np.ascontiguousarray(v,dtype='<f8').tobytes()
    buffer.write(raw)
    return sha256(raw).hexdigest()


def branch(tag,yr,panel,axis,raw,data,out,buffer,extra):
    names = sorted(panel.ticker.unique())
    archive = {h:[] for h in f.H}
    for b in blocks(yr):
        cut,end = np.datetime64(b.start_time,'D'),np.datetime64(b.end_time,'D')
        days = axis[(axis>=cut)&(axis<=end)]
        sub = panel.loc[panel.date<=pd.Timestamp(end)]
        side = p.query(sub,days,names)['t']
        features,aligned,net = extract(axis,raw,days,cut)
        for t,(d,e) in zip(days,aligned):
            out['dates'].append(dict(branch=tag,block=str(b),s=str(t),d=str(d),e=str(e)))
        for j,k in zip(*np.triu_indices(17,1)):
            out['graph'].append(dict(branch=tag,block=str(b),left=names[j],right=names[k],
                              **dict(zip(g.CHANNELS+'N',net[:,j,k]))))
        for h in f.H:
            key = dict(branch=tag,block=str(b),h=h)
            base = data[tag,h,str(b)]
            forecasts,params = g.apply(archive[h],cut,features,base)
            for item in params:
                item['ticker'] = names[item.pop('index')]
            hashes = {r:pack(buffer,m) for r,m in forecasts.items()}
            out['features'].append(dict(**key,days=len(days),sha256=pack(extra,g.pack24(features))))
            points = dict(ledger=[],groups=[],params=params,counts=[],decomposition=[])
            for j,name in enumerate(names):
                for r in g.MODELS:
                    orig = base['XP'][:,j]
                    changes = np.sum(abs(forecasts[r][:,j]-orig)>1.e-14+1.e-10*orig)
                    points['counts'].append(dict(ticker=name,rule=r,different=changes))
            y,tp = p.labels(sub,days,names,h)
            evaluate(names,days,str(b)==str(yr),y,forecasts,side,hashes,points)
            points['gains'] = [dict(parent=b0,**row) for a,b0 in g.PAIRS
                               for row in f.gains(days,tp,y,forecasts,[(a,b0)])]
            loss = {r['rule']:r['loss'] for r in points['ledger']}
            points['decomposition'] = list(g.split(y,forecasts))
            for r in points['gains']+points['decomposition']:
                np.testing.assert_allclose(loss[r.get('parent','XP')]-loss[r['signal']],r['gain'],atol=1.e-11,rtol=1.e-10)
            for k,items in points.items():
                out[k].extend(dict(**key,**item) for item in items)
            if str(b)!=str(yr):
                archive[h].append(g.sample(names,days,features,y,tp,base['XP']))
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
            controls = ['B','XP','T','P','OR',s+'L',s+'E',s+'G',s+'U',s+'C']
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
    guard(648,check,649)
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_queue649.py'],check=True)
    data = {k:[] for k in ('ledger','params','dates','features','counts','gains','groups','decomposition','graph')}
    data['support'] = support()
    try:
        viable(data['support'])
    except ValueError:
        payload = pd.DataFrame(data['support']).to_csv(index=False).encode()
        DIR.mkdir(exist_ok=True)
        dst = DIR/'support.csv'
        if check:
            if dst.read_bytes()!=payload:
                raise ValueError('support changed')
        else:
            with dst.open('xb') as f0:
                f0.write(payload)
        if export:
            raise ValueError('no forecasts')
        print('Insufficient historical support')
        return
    previous = []
    buffer,extra = io.BytesIO(),io.BytesIO()
    for tag,yr in [('full',2016),('T2019',2018)]:
        fresh,part = cache621.load(tag)
        previous.append(part)
        branch(tag,yr,*g.panel_data(f'{yr}-12-31'),fresh,data,buffer,extra)
    old = pd.concat(previous,ignore_index=True)
    result = {k:pd.DataFrame(v) for k,v in data.items()}
    result['decision'] = decision(result)
    ledger = result['ledger']
    if len(ledger)!=1242:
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
    validate(feat,result['features'],24)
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
