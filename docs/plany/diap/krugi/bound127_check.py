"""C127 fixed-composition constraints. No strategy, bars, position or price readers."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import fsum, isfinite
import os
from pathlib import Path
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = ROOT/'data/run/diap_c126_independent_01/selected'
OUT = HERE.parent/'state/bound127_check'
CONTRACT = 'fc820d9f9642b1c157240079311812372bad819cf1ce397558f01affdf098ac2'
START,END = pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-30')
YEARS = ((END-START).days+1)/365.25
TARGETS = {'S5':(1.9,57.8,1.8),'S6':(4.7,61.4,3.7)}
EPS = 2e-12
COLUMNS = ['ticker','den','net','vhody','eksp']


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(root,relative,digests,expected=None):
    filename = root/relative
    check(filename.resolve()==filename and root in filename.parents,'path')
    raw = filename.read_bytes()
    sig = sha256(raw).hexdigest()
    digests[str(filename.relative_to(root))] = sig
    check(expected is None or sig==expected,'sha256 '+str(relative))
    return raw


def daily_series(group,calendar):
    cells = group.set_index('den',verify_integrity=True).reindex(calendar,fill_value=0.)
    wins = active = fixable = entries = 0
    drop = bound = dd = floor = 0.
    for i,r in enumerate(cells.itertuples()):
        value = float(r.net)
        check(isfinite(value) and 0 <= r.eksp <= 1 and r.vhody in (0,1),'daily domain')
        if r.eksp > 0:
            active += 1
            wins += int(value>0)
            fixable += int(r.vhody==1 and value<=0)
        if r.vhody:
            check(r.eksp>0,'inactive entry')
            entries += 1
        if not i:
            continue
        drop = max(0.,drop-value)
        bound = 0. if r.vhody else max(0.,bound-value)
        dd = max(dd,drop)
        floor = max(floor,bound)
    check(floor<=dd+EPS,'impossible floor')
    return dict(dd=100*dd,floor=100*floor,active=active,wins=wins,fixable=fixable,entries=entries)


def constraints(frame,strategy,mera):
    check(frame.den.notna().all() and frame.den.between('2014-01-01',END).all(),'R only')
    rows = frame[frame.den>=START]
    check(rows.ticker.notna().all() and rows.ticker.nunique()==17,'fixed 17')
    days = pd.DatetimeIndex(rows.den.unique()).sort_values()
    check(days.equals(days.normalize()),'dates')
    data = {t:daily_series(g,days) for t,g in rows.groupby('ticker')}
    terms = list(data.values())
    def mean(values):
        return fsum(values)/17
    dd = mean(v['dd'] for v in terms)
    floor = mean(v['floor'] for v in terms)
    def ratio(row,upper):
        return (row['wins']+upper*row['fixable'])/max(1,row['active'])
    win = 100*mean(ratio(v,0) for v in terms)
    ceiling = 100*mean(ratio(v,1) for v in terms)
    want_dd,want_win,want_income = TARGETS[strategy]
    need = max(0.,want_win-win)
    available = ceiling-win
    fraction = need/available if available>0 else 0. if need==0 else None
    entries = sum(v['entries'] for v in terms)
    net = fsum(rows.net)
    income = net/17/YEARS*100
    limit = want_income*(1-mera)
    result = dict(dd=dd,floor=floor,dd_gap=floor-want_dd,win=win,ceiling=ceiling,win_need=need,
                  fraction=fraction,income=income,entries=entries,limit=limit,tickers=data)
    for label,goal in [('target',want_income),('limit',limit)]:
        total = max(0.,goal/100*YEARS*17-net)*10000
        result[label+'_sum_bps'] = total
        result[label+'_mean_bps'] = total/entries if entries else None
    return result


def compare_metrics(report,m):
    for key,value in [('prosadka_pct',-report['dd']),('dolya_pribylnyh_dnej_pct',report['win']),
                      ('dohodnost_pct',report['income']),('let',YEARS)]:
        check(abs(value-m[key])<=EPS,'published '+key)
    check(report['entries']==m['vhodov'],'entry count')
    check(sum(v['active'] for v in report['tickers'].values())==m['dnej_v_pozicii'],'active count')


def extract(root,digests):
    life = list(map(json.loads,read(root,'lifecycle.jsonl',digests).splitlines()))
    check(life[-1]['status']=='RUN_SUCCESS','incomplete archive')
    def view(label,kind):
        event, = [e for e in life if e['status']=='SUCCESS' and e['name']=='C126:'+label]
        manifest = json.loads(read(root,event['manifest'],digests,event['manifest_sha256']))
        check(manifest['name']==event['name'] and manifest['attempt_id']==event['attempt_id'],'manifest')
        return manifest['views'][kind]
    result = {}
    for s in ('S5','S6'):
        limit = view('CTRL-'+s,'normalized_cut_fullraw')['metrics']['mera']
        ref = view('REF118-'+s,'primary')
        artifact = ref['artifacts']['dni']
        check(Path(artifact['path']).parts[-2:]==('primary','dni.parquet'),'not daily')
        raw = read(root,artifact['path'],digests,artifact['sha256'])
        table = pd.read_parquet(BytesIO(raw),columns=COLUMNS)
        check(len(table)==artifact['rows'],'table length')
        result[s] = constraints(table,s,limit)
        compare_metrics(result[s],ref['metrics'])
    return result


def emit(stream,obj):
    print(json.dumps(obj,sort_keys=True,allow_nan=False),file=stream,flush=True)
    os.fsync(stream.fileno())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def run(root,prefix):
    hashes = {}
    with prefix.with_suffix('.jsonl').open('x') as log:
        emit(log,dict(status='START',utc=stamp()))
        try:
            read(ROOT,Path(__file__).resolve().relative_to(ROOT),hashes)
            read(ROOT,'docs/plany/diap/kartochki/C127_BOUND.md',hashes,CONTRACT)
            read(ROOT,'scripts/diap/c_pokazateli.py',hashes)
            data = extract(root,hashes)
            outputs = {}
            for file,content in [(prefix.with_suffix('.json'),data),
                                 (prefix.with_name(prefix.name+'_sha256.json'),hashes)]:
                with file.open('x') as stream:
                    emit(stream,content)
                outputs[file.name] = sha256(file.read_bytes()).hexdigest()
            emit(log,dict(status='SUCCESS',utc=stamp(),outputs=outputs))
            return data
        except BaseException as exc:
            emit(log,dict(status='ERROR',utc=stamp(),error=repr(exc),sources=hashes))
            raise


def synthetic(root):
    dates = pd.date_range('2015-01-05',periods=6)
    days = pd.DataFrame([('T'+str(i),d,0.,0,0.) for i in range(17) for d in dates],columns=COLUMNS)
    days.loc[:5,'net'] = [-.10,-.01,-.02,0.,.01,-.03]
    days.loc[:5,'vhody'] = [1,0,1,0,1,0]
    days.loc[:5,'eksp'] = [.5,1.,.5,1.,.5,1.]
    days.loc[6:7,'net'] = [0.,.01]
    days.loc[6:7,'eksp'] = [.5,1.]
    days.loc[6,'vhody'] = 1
    days = days.drop(13)
    probe = days.loc[:5].copy()
    probe['net'] = [-1.,-.01,-.02,-.03,-.20,-.02]
    probe['vhody'] = [1,0,0,0,1,0]
    line = daily_series(probe,dates)
    check(abs(line['dd']-28.)<EPS and abs(line['floor']-6.)<EPS,'multi-day bound')
    lifecycle = []
    for s in TARGETS:
        info = constraints(days,s,2.)
        a,b,c = (info['tickers']['T'+str(i)] for i in (0,1,2))
        check(abs(a['dd']-5.)<EPS and abs(a['floor']-3.)<EPS,'DD reset')
        check(a['active']==6 and a['wins']==1 and a['fixable']==2,'fixed sale')
        check(b['fixable']==1 and c['active']==0 and c['floor']==0,'zero and missing')
        check(abs(info['ceiling']-150/17)<EPS and info['limit_mean_bps']==0.,'ceiling')
        goal = TARGETS[s][2]
        check(abs(info['target_mean_bps']-((goal*17*YEARS*100+1400)/4))<1e-8,'bps')
        for tag in ('CTRL','REF118'):
            path = root/(tag+'-'+s)
            path.mkdir()
            view = {'metrics':dict(mera=2.)}
            name = 'normalized_cut_fullraw'
            if tag=='REF118':
                name = 'primary'
                (path/name).mkdir()
                f = path/name/'dni.parquet'
                days.to_parquet(f,index=False)
                view['metrics'].update(prosadka_pct=-5/17,dolya_pribylnyh_dnej_pct=100*(1/6+1/2)/17,
                                       dohodnost_pct=-14/YEARS/17,vhodov=4,let=YEARS,dnej_v_pozicii=8)
                view['artifacts'] = dict(dni=dict(rows=len(days),path=str(f.relative_to(root)),
                                                  sha256=sha256(f.read_bytes()).hexdigest()))
            event = dict(name='C126:'+path.name,attempt_id=path.name)
            m = path/'manifest.json'
            m.write_text(json.dumps(dict(**event,views={name:view})))
            lifecycle.append(dict(**event,status='SUCCESS',manifest=str(m.relative_to(root)),
                                  manifest_sha256=sha256(m.read_bytes()).hexdigest()))
    lifecycle.append(dict(status='RUN_SUCCESS'))
    (root/'lifecycle.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in lifecycle))
    run(root,root/'ok')
    try:
        run(root,root/'ok')
    except FileExistsError:
        pass
    else:
        raise AssertionError('overwritten')
    (root/'REF118-S6/primary/dni.parquet').write_bytes(b'changed')
    try:
        run(root,root/'bad')
    except ValueError as exc:
        check('sha256' in str(exc),'wrong mutation failure')
    else:
        raise AssertionError('unverified dni')
    for key,terminal in [('ok','SUCCESS'),('bad','ERROR')]:
        rows = list(map(json.loads,(root/(key+'.jsonl')).read_text().splitlines()))
        check([r['status'] for r in rows]==['START',terminal],'journal')
        check(all(datetime.fromisoformat(r['utc']).tzinfo==timezone.utc for r in rows),'UTC')
    print('PASS generated DD, mean17, active, bps, SHA, UTC, immutable')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--generated',action='store_true')
    group.add_argument('--independent',action='store_true')
    if parser.parse_args().generated:
        with tempfile.TemporaryDirectory() as tmp:
            synthetic(Path(tmp).resolve())
    else:
        run(ARCHIVE,OUT)
