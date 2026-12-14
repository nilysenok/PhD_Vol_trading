"""Preregistered R-only reference archive. Separate immutable output per role."""
import csv
import json
import os
import sys
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import RunStore, durable_json, save_table, verify_table, file_sha, canonical
from c104_registry import HEADER
from c104_provenance import ROOT, BASE
from c107_independent_book import _one, WINDOW
from c107_independent_metrics import portfolio

CEL = BASE.parent/'cel'
SCRIPTS = ROOT/'scripts/diap'
sys.path.insert(0,str(SCRIPTS))
import c_variant as V
import c_dannye as D
import c_dvizhok as E
import c_pokazateli as P
ROLES = ['author','independent']


def require(ok,what):
    if not ok:
        raise ValueError(what)


def inventory():
    records = list(csv.DictReader((CEL/'propuska.csv').open()))
    require(len(records)==len({r['hash'] for r in records})==39,'39 openings')
    for i,r in enumerate(records,1):
        r['op'] = json.loads((CEL/'vorota'/str(i)/'opisanie.json').read_text())
        require(V.hash_opisaniya(r['op'])==r['hash'] and r['op']['strategiya']==r['strategiya'],'opening')
    require(all(r['op']['storony']=='long' for r in records),'long only')
    require(sum(r['op']['tf']=='H1' for r in records)==5,'timeframes')
    return records


def bindings():
    files = [*SCRIPTS.glob('c_*.py'),*BASE.glob('reference39*.py'),BASE/'c104_artifacts.py',
        BASE/'c104_provenance.py',BASE/'c104_registry.py',BASE/'c107_independent_book.py',
        BASE/'c107_independent_metrics.py',BASE.parent/'kartochki/R39.md',CEL/'propuska.csv']
    return dict(records=inventory(),sha={str(f.relative_to(ROOT)):file_sha(f) for f in files})


def load(tf):
    import c_dividendy as DV
    import c_indeks as IX
    end = WINDOW[1]
    require(D.konec_rezhima('razrabotka')==end,'R horizon')
    p = D.PUTI
    return D.sobrat_rynok(D.chitat_bary(tf,end,p,D.BUMAGI),D.chitat_imoex(p['imoex'],end),
        D.stavka('razrabotka'),tf,'razrabotka',end,
        dividendy=DV.zagruzit(end,p['dividendy'],sha=p.get('dividendy_sha')),
        indeks=IX.chitat(p['imoex'],end))


def bounded(m,tf):
    require(m['rezhim']=='razrabotka' and m['tf']==tf and m['konec']==WINDOW[1],'R mode')
    require(set(m['bary'])==set(m['bumagi'])==set(D.BUMAGI),'R symbols')
    for axis in [m['dni'],m['setka'],m['stavka'].index]:
        require(len(axis)>0 and axis.is_unique and axis.is_monotonic_increasing and
                axis.max().normalize()<=WINDOW[1],'R calendar')
    for b in m['bary'].values():
        t = pd.DatetimeIndex(b.vremya)
        require(len(t)>0 and t.is_unique and t.is_monotonic_increasing and
                t.max().normalize()<=WINDOW[1] and np.array_equal(t.normalize(),b.den),'R bars')


def book(m,r,role):
    res = E.poschitat(m,r['op'],s_poziciyami=True)
    require(res['hash']==r['hash'],'descriptor hash')
    x = res['pozicii']
    require(np.isfinite(x.poz).all() and (x.poz>=0).all(),'long positions')
    names = sorted(m['bary'])
    require(len(names)==17 and set(x.ticker)==set(names),'universe')
    if role=='author':
        d = res['dni']
        p = P.ryad_portfelya(d,m['stavka'],WINDOW,names)
    else:
        days = []
        for ticker,part in x.groupby('ticker'):
            b = m['bary'][ticker]
            require(np.array_equal(b.vremya,part.vremya),'bar identity')
            days.append(_one(ticker,b,part.poz.to_numpy())[1])
        d = pd.concat(days,ignore_index=True)
        p = portfolio(d,m['stavka'],names,WINDOW)[0]
    require(np.isfinite(p[['r','total']]).all().all() and len(p)>0,'undefined R')
    return dict(positions=x.reset_index(drop=True),days=d.sort_values(['ticker','den']).reset_index(drop=True),
                returns=p[['r','total']].rename_axis('date').reset_index())


def register(path,r,start):
    with path.open('a+',newline='') as f:
        f.seek(0)
        lines = list(csv.reader(f))
        writer = csv.writer(f)
        if not lines:
            writer.writerow(HEADER)
        else:
            require(lines[0]==HEADER,'registry schema')
        text = f"R39-{r['nomer']}; START; "+canonical(start)
        writer.writerow([max(1,len(lines)),text,*['']*6])
        f.flush()
        os.fsync(f.fileno())


def stage(role,root,folder,loader,proof):
    require(role in ROLES,'role')
    paths = {s:folder/f'prosmotry_r39_{role}_{s}.csv' for s in ('S5','S6')}
    require(not any(p.exists() for p in paths.values()),'prior attempts')
    store = RunStore(root,dict(role=role,proof=proof))
    markets,results = {},[]
    for i,r in enumerate(proof['records'],1):
        key = dict(name=r['nomer'],strategy=r['strategiya'],attempt_id=uuid.uuid4().hex)
        start = store.log('START',**key)
        try:
            register(paths[key['strategy']],r,start)
            tf = r['op']['tf']
            if tf not in markets:
                m = markets[tf] = loader(tf)
                bounded(m,tf)
            m = markets[tf]
            sub = root/str(i)
            sub.mkdir()
            artifacts = {k:save_table(t,sub/(k+'.parquet'),root) for k,t in book(m,r,role).items()}
            rec = dict(start=start,operation=r['hash'],market=m['klyuch'],tables=artifacts)
            durable_json(sub/'manifest.json',rec)
            store.log('SUCCESS',**key,manifest_sha256=file_sha(sub/'manifest.json'))
            results.append(rec)
        except BaseException as e:
            store.log('ERROR',**key,exception=repr(e))
            raise
    require(proof==bindings(),'freeze')
    store.finish(results)


def run(role,go):
    if go!='ROOT_GO_R39' or role not in ROLES:
        raise PermissionError('R39 authority')
    proof = bindings()
    if proof!=json.loads((BASE.parent/'state/reference39_freeze.json').read_text()):
        raise PermissionError('R39 proof mismatch')
    stage(role,ROOT/f'data/run/diap_r39_{role}_01',CEL,load,proof)
