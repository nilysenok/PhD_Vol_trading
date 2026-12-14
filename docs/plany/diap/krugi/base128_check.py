"""One independent C128_BASE read of the two allowed C126 R trade lists."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import fsum
import os
from pathlib import Path
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
ARCHIVE = PROJECT/'data/run/diap_c126_independent_01/selected'
OUT = HERE.parent/'state/base128_check'
CARD = '27d0b51a18c0752165918f7e592048f7ae360c5157fa87c14929c6ee7c70b0b7'
VIEWS = {'S5':('C126:REF118-S5','primary'),'S6':('C126:CTRL-S6','normalized_cut_fullraw')}
COLUMNS = ['trade_id','ticker','vhod','vyhod','rezultat']
START,STOP = pd.Timestamp('2015-01-01'),pd.Timestamp('2021-12-31')


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(root,path,hashes,expected=None):
    f = root/path
    require(f.resolve()==f and root in f.parents,'outside archive')
    b = f.read_bytes()
    sig = sha256(b).hexdigest()
    hashes[str(f.relative_to(root))] = sig
    require(expected is None or sig==expected,'SHA '+str(path))
    return b


def load(root,life,s,hashes):
    name,view = VIEWS[s]
    events = [r for r in life if r['name']==name]
    require([r['status'] for r in events]==['START','SUCCESS'],'attempt state')
    first,end = events
    path = Path(end['manifest'])
    require(len(path.parts)==2 and path.name=='manifest.json','manifest path')
    m = json.loads(read(root,path,hashes,end['manifest_sha256']))
    for k in ('attempt_id','run_id','strategy','name','provenance_sha256'):
        require(first[k]==end[k]==m[k],'mismatched '+k)
    require(m['strategy']==s and m['run_id']==life[-1]['run_id'],'foreign result')
    record = m['views'][view]
    tables = []
    for key in ('trades','best5_selected'):
        ref = record['artifacts'][key]
        require(Path(ref['path'])==path.parent/view/(key+'.parquet'),'foreign table')
        content = read(root,ref['path'],hashes,ref['sha256'])
        columns = COLUMNS if key=='trades' else COLUMNS+['removed']
        rows = pd.read_parquet(BytesIO(content),columns=columns)
        require(len(rows)==ref['rows'],'table length')
        tables.append(rows)
    return tables[0],tables[1],record['metrics']['removed_best5']


def classify(s,t,best,n):
    t = t.copy()
    for c in ('vhod','vyhod'):
        t[c] = pd.to_datetime(t[c])
    require(t.vhod.notna().all() and t.vhod.lt(STOP).all(),'trade outside R')
    require((t.vyhod.isna() | ((t.vyhod>=t.vhod)&(t.vyhod<STOP))).all(),'exit window')
    require(t.trade_id.notna().all() and t.trade_id.is_unique,'trade identity')
    t = t.loc[t.vhod>=START].set_index('trade_id')
    require(t.ticker.notna().all() and t.rezultat.notna().all(),'missing trade')
    best = best.set_index('trade_id')
    require(best.index.is_unique and best.index.isin(t.index).all(),'W5 identity')
    require(len(best)==n and best.removed.notna().all() and best.removed.all(),'W5 count')
    subset = t.loc[best.index]
    for key in ('ticker','vhod','vyhod','rezultat'):
        x,y = subset[key],best[key]
        require((x.eq(y)|(x.isna()&y.isna())).all(),'W5 '+key)
    t = t.sort_values(['ticker','vhod'])
    t['removed'] = t.index.isin(best.index)
    t['day'] = t.vhod.dt.normalize()
    exit_day = t.vyhod.dt.normalize()
    groups = {'all':pd.Series(True,index=t.index)}
    if s=='S5':
        block = t.groupby('ticker')
        first = block.cumcount()==0
        previous = block.rezultat.shift()
        require((first|(t.day>exit_day.groupby(t.ticker).shift())).all(),'same-day or overlapping')
        multi = t.groupby('day').ticker.transform('nunique')>=2
        groups.update(first=first,loss=previous<0,nonloss=previous>=0,multi=multi,single=~multi)
        partitions = [('first','loss','nonloss'),('multi','single')]
    else:
        same = t.day==exit_day
        groups.update(day=same,other=~same)
        partitions = [('day','other')]
    for names in partitions:
        require(all(sum(flags)==1 for flags in zip(*(groups[key] for key in names))),'partition')
    result = {}
    for part in ('R1','R2'):
        window = (t.day.dt.year<=2018) == (part=='R1')
        for label,flag in groups.items():
            items = t.loc[flag&window]
            result[s+'/'+label+'/'+part] = [len(items),int(items.day.nunique()),int(items.ticker.nunique()),
                int(items.removed.sum()),fsum(items.rezultat),fsum(items.rezultat[~items.removed])]
        for names in partitions:
            for index in (0,3,4,5):
                total = result[s+'/all/'+part][index]
                parts = fsum(result[s+'/'+label+'/'+part][index] for label in names)
                require(abs(total-parts)<=(0. if index<4 else 2e-12),'reconciliation')
    return result


def emit(f,status,**fields):
    row = dict(status=status,utc=datetime.now(timezone.utc).isoformat(),**fields)
    print(json.dumps(row,sort_keys=True,allow_nan=False),file=f,flush=True)
    os.fsync(f.fileno())


def run(root,prefix):
    inputs = {}
    with prefix.with_suffix('.jsonl').open('x') as log:
        emit(log,'START')
        try:
            read(PROJECT,Path(__file__).resolve().relative_to(PROJECT),inputs)
            read(PROJECT,'docs/plany/diap/kartochki/C128_BASE.md',inputs,CARD)
            life = list(map(json.loads,read(root,'lifecycle.jsonl',inputs).splitlines()))
            require(life[-1]['status']=='RUN_SUCCESS','archive incomplete')
            groups = {}
            for s in VIEWS:
                groups.update(classify(s,*load(root,life,s,inputs)))
            require(len(groups)==18,'coverage')
            doc = dict(groups=groups,sha256=inputs)
            payload = (json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
            with prefix.with_suffix('.json').open('xb') as dst:
                dst.write(payload)
                dst.flush()
                os.fsync(dst.fileno())
            emit(log,'SUCCESS',sha256=sha256(payload).hexdigest(),groups=len(groups))
            return groups
        except BaseException as exc:
            emit(log,'ERROR',error=repr(exc),sha256=inputs)
            raise


def synthetic(root):
    life = []
    for s,(name,view) in VIEWS.items():
        t = pd.DataFrame([(0,'AA','2018-12-27','2018-12-28',-1.),
                          (1,'AA','2019-01-02','2019-01-03',0.),
                          (2,'AA','2019-01-04',None,1.),
                          (3,'BB','2019-01-02','2019-01-04',2.)],columns=COLUMNS)
        for k in ('vhod','vyhod'):
            t[k] = pd.to_datetime(t[k])
        if s=='S6':
            t.loc[3,'vyhod'] = t.loc[3,'vhod']
        b = t.loc[[3]].assign(removed=True)
        for broken,mutant,why in [(t,pd.concat([b,b]),'W5 identity'),
                                  (t,b.assign(rezultat=99.),'W5 rezultat')]:
            try:
                classify(s,broken,mutant,1)
            except ValueError as exc:
                require(str(exc)==why,'unexpected rejection')
            else:
                raise AssertionError(why)
        if s=='S5':
            changed = t.copy()
            changed.loc[1,'vyhod'] = changed.loc[2,'vhod']
            try:
                classify(s,changed,b,1)
            except ValueError as exc:
                require('overlapping' in str(exc),'wrong failure')
            else:
                raise AssertionError('overlap accepted')
        folder = root/s/view
        folder.mkdir(parents=True)
        refs = {}
        for label,rows in [('trades',t),('best5_selected',b)]:
            dest = folder/(label+'.parquet')
            rows.to_parquet(dest,index=False)
            refs[label] = dict(path=str(dest.relative_to(root)),sha256=sha256(dest.read_bytes()).hexdigest(),
                               rows=len(rows))
        common = dict(name=name,run_id='synthetic',attempt_id=s,strategy=s,provenance_sha256='fake')
        m = folder.parent/'manifest.json'
        m.write_text(json.dumps(dict(**common,views={view:dict(metrics=dict(removed_best5=1),artifacts=refs)})))
        life.append(dict(**common,status='START'))
        life.append(dict(**common,status='SUCCESS',manifest=str(m.relative_to(root)),
                         manifest_sha256=sha256(m.read_bytes()).hexdigest()))
    life.append(dict(name='run',status='RUN_SUCCESS',run_id='synthetic'))
    (root/'lifecycle.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in life))
    g = run(root,root/'ok')
    require(g['S5/loss/R2']==[1,1,1,0,0.,0.] and g['S5/nonloss/R2']==[1,1,1,0,1.,1.],'carry')
    require(g['S5/multi/R2']==[2,1,2,1,2.,0.] and g['S6/day/R1']==[0]*6,'multi')
    require(g['S6/day/R2']==[1,1,1,1,2.,0.] and g['S6/other/R2']==[2,2,1,0,1.,1.],'right mark')
    try:
        run(root,root/'ok')
    except FileExistsError:
        pass
    else:
        raise AssertionError('reused path')
    dest.write_bytes(b'changed')
    try:
        run(root,root/'bad')
    except ValueError as exc:
        require('SHA' in str(exc),'wrong SHA failure')
    else:
        raise AssertionError('mutation')
    for key,status in [('ok','SUCCESS'),('bad','ERROR')]:
        events = list(map(json.loads,(root/(key+'.jsonl')).read_text().splitlines()))
        require([e['status'] for e in events]==['START',status],'journal')
    print('PASS generated R1/R2, multi, open, zero, W5, overlap, SHA, immutable, UTC journal')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--generated',action='store_true')
    mode.add_argument('--independent',action='store_true')
    if parser.parse_args().generated:
        with tempfile.TemporaryDirectory() as tmp:
            synthetic(Path(tmp).resolve())
    else:
        run(ARCHIVE,OUT)
