"""Synthetic full chain; no real source location is available to this executable."""
import os
import shutil
import signal
import sys

import pandas as pd

from s507.storage import (Books,NAMES,MIB,MODES,BASE,HERE,checked_bytes,
                               digest,parse_entry,packed,require,TEMP,ROLES)
from s507.engine import Engine
from s507.fixture import generate
from s507 import proof as evidence
from s507.reader import inspect,restore as saved
from candidate.numbers import reconcile
from s502.finance import compare_campaigns
from capital05_audit import compare_books,size_only
from r05_adapter import fingerprints
from r05_projection import pinned
from r05_restore import restore,metadata118
from r05_replay import emit,parity,sha
from wave05_run import inventory,_descriptors
from wave05_store import REF
from wave05_review import reference,evening,same_sign

from s507.storage import CAPS
from s507.meter import RESERVE, Meter, FIELDS, admission, allowance, replay


FOLDER = HERE/'s507'


def freeze():
    from s502.smoke import freeze as old
    source=old()
    names=['engine.py','fixture.py','artificial.py','rights.py','pack.py','examples.py',
           'storage.py','reader.py','smoke.py','schema.py','author.py','peer.py','coverage.py',
           'proof.py','limits.py','funding.py','codec.py','meter.py','account.py',
           'test_calendar_s507.py','test_rights_s507.py','test_edges_s507.py','test_groups_s507.py',
           'test_codec_s507.py','test_funding_s507.py','test_limits_s507.py','test_meter_s507.py',
           'test_proof_s507.py','UNITS.md','SMOKE.md',
           '../s506/schema.py','../s506/engine.py','../s506/test_calendar_s506.py',
           '../s506/author.py','../s506/peer.py','../s506/rights.py','../s506/coverage.py',
           '../s506/artificial.py','../s506/grid.py','../s505/reserve.py','../s503/schema.py',
           '../s504/prefix.py','../s504/settle.py','../s504/coverage.py','../s504/schema.py']
    pins={
        '../DRAFT07.md':'46e793eccd31ab28a0e0b20d0e729e995ec9f40719ed52abf20fae0488a89652',
        '../COMPARE07.md':'e3be387c39c8690f213524590de4174996b56de26e23dcce9dc92af145cd7824',
        '../ECONOMY07.md':'d513d26632d50ba35d8e675f52f7009651a349f4d95db19949d2de51c64f9ff4',
        '../TRIAL07.md':'9d870d91b21ef25a0caf591d5df1433412d4f07258bcd7da788350883dde7d0f',
        '../NOTES07.md':'53090d1e932bc71e530adc0555e9b50c6f14bf84f78efadf1f07031f6cb1c209',
        '../EXAMPLES07.md':'91cfb26f0d5194b2dce89da1563b7ffc98c315050db762777838240cc062c0a3',
        '../MARGIN07.md':'0eb505bbc7f568924a50c19867a060e0eac07b4b405687a33e07a0681df44f3c',
        '../../S507_REVIEW.md':'686983fa64d2735b4ef737fd87d384f9eb4777d81209b12da510784160d40173',
        '../../S6/peer507/REVIEW.md':'de1d92003760b7cadb39ea104fcb4466daf598f9eb1eec480589a03b18098340',
        '../METHOD07.md':'bf9a0d052682eeca009af12b7df412bbff58c2c3e63952816fe36a2faebef85d',
        '../DECISION07.md':'284120a3fb3626613057440c6bba32219c72dd0e1d548380e60f54c10d3b9ca9',
        '../CARD07.md':'5ec50ed88d4f6f256f47732d672ba38e80edc4050923e9a931509f3e99dce9a7',
    }
    source['s507']={name:sha(FOLDER/name) for name in [*names,*pins]}
    require(all(source['s507'][k]==v for k,v in pins.items()),'review')
    return source


def bytes_used(path):
    return sum(s.stat().st_size for s in path.rglob('*') if s.is_file())


def dispatch(session,paths,proof,gate,log):
    price,aux,old = paths
    gate()
    session.guard()
    require(not session.starts and parse_entry(checked_bytes(session.boot))['status']=='START','boot')
    role = session.role
    spec = proof['pins']
    input_meta,_ = metadata118(old,role,spec['pins118'])
    require(input_meta['control_descriptors']==_descriptors()
            and (input_meta.get('synthetic') is True)==(session.mode!='R'),'scope evidence')
    history = list(map(parse_entry,pinned(old,'lifecycle.jsonl',spec['pins118'][1]).splitlines()))
    success, = [e for e in history if e['name']==REF and e['status']=='SUCCESS']
    gate()
    views,fx = restore(price,aux,old,role,**spec)
    gate()
    timers={} if session.mode in MODES else None
    engine = Engine(views,role,timers)
    session.inputs(dict(run_id=session.uid,role=role,inputs=fx,units=engine.panel.report,
                        reference=dict(manifest=success['manifest'],sha256=success['manifest_sha256'])))
    def announce(start,csv):
        emit(log,'CALL',role=role,start=start,csv=csv)
    for name in NAMES:
        session.attempt(name,engine.compute,gate,announce)
    require(fingerprints(views)==fx,'changed market')
    session.finish()
    return timers


def compatible(tables):
    """Align only empty comparisons in memory, after authenticating the actual dtypes."""
    result = {}
    for key,frame in tables.items():
        result[key] = frame
        if not len(frame):
            floats = {'fee','old_x','x','delta_x','rezultat','ves','net','eksp','oborot','komissiya'}
            stamps = {'vhod','vyhod','timestamp','deduction_day'}
            result[key] = frame.astype({k:'float64' if k in floats else 'datetime64[ns]'
                                        for k in set(frame)&(floats|stamps)})
    return result


def review(root,mode,source):
    journal = list(map(parse_entry,checked_bytes(root/'wave.jsonl').splitlines()))
    events = ['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED']
    require([e['status'] for e in journal[:61]]==['START']+events*2 and len(journal) in (61,62)
            and journal[0]['name']==root.name and journal[0]['mode']==mode and
            journal[0]['sources']==source,'journal')
    readers,inputs,hashes = [],[],{}
    for index,role in enumerate(ROLES):
        entries = journal[1+30*index:31+30*index]
        proof = entries[1]['proof']
        base = root/role
        oracle = root/'generated'/role
        require(all(e['role']==role for e in entries) and proof==entries[-1]['proof'] and
                proof['method']==digest(packed(source)) and entries[-1]['files']==inventory(base)
                and entries[2]['boot']==digest(checked_bytes(base/'boot.jsonl').splitlines()[0]+b'\n'),
                'receipt')
        views,fx = inspect(base,mode,role,proof,entries[3:-1])
        require(fx['run_id']==entries[2]['run_id'],'run identity')
        hashes[role] = reference(base,oracle/'C118',views[BASE],fx,oracle/'writer')
        inputs.append(fx['inputs'])
        readers.append(saved(base,role,views))
    return reconcile_books(readers,inputs,hashes,mode)


def reconcile_books(readers,inputs,hashes,mode=None):
    records=[{},{}]
    refs = [next(g) for g in readers]
    common = parity((*refs[0],inputs[0]),(*refs[1],inputs[1]))
    counts = evening(refs[0][0])
    require(counts==evening(refs[1][0]),'REF')
    ceiling = 0.
    summary = {}
    for book in NAMES[1:]:
        books = [(compatible(t),v) for t,v in (next(g) for g in readers)]
        same_sign(books[0][1],books[1][1])
        compare_campaigns(books[0][0],books[1][0])
        ceiling = max(ceiling,compare_books(*books))
        for (tables,score),(base,_),cache in zip(books,refs,records):
            if mode in MODES:
                evidence.add(cache,book,tables)
            if book=='E_REF':
                size_only(compatible(base),tables)
            reduced = reconcile(tables)
            require(reduced['removed']==score['removed_best5'],'trim')
        summary[book] = dict(trades=len(books[0][0]['trades']), removed=reduced['removed'])
    result=dict(ref=common,execution=counts,maximum=ceiling,roles=hashes,books=summary)
    if mode in MODES:
        a,b=[evidence.verify(cache,mode) for cache in records]
        require(a==b,'role coverage')
        result['coverage']=a
    return result


def perform(ROOT,mode,role,source,events):
    CAP=CAPS[mode]
    log=ROOT/'wave.jsonl'
    root=ROOT/role
    oracle=ROOT/'generated'/role
    emit(log,'SETUP',role=role)
    proof=dict(pins=generate(oracle.parent,role,mode),method=digest(packed(source)))
    size=bytes_used(oracle)
    limit=allowance(size,mode)
    pending=CAP if role=='author' else 0
    events.update(oracle=size,limit=limit,pending=pending,reserve=RESERVE)
    emit(log,'OPEN',role=role,proof=proof)
    root.mkdir()
    admission(root,role,limit,RESERVE,pending,size,mode)
    meter=Meter(root,limit,pending,events['records'])
    def gate():
        require(ROOT.resolve()==ROOT and ROOT.parent==TEMP and oracle.resolve()==oracle and
                root.resolve()==root and root.parent==ROOT and root.name==role,'scope')
        require(meter.limit==limit and meter.reserve==RESERVE and meter.pending==pending,'cap drift')
    gate()
    session=Books(meter,role,mode,proof)
    try:
        emit(log,'BOOT',role=role,run_id=session.uid,boot=sha(session.boot))
        timers=dispatch(session,(oracle/'M10',oracle/'1734',oracle/'C118'),proof,gate,log)
        gate()
        files=inventory(root)
        meter.check()
        events['sha256']=digest(packed(events['records']))
        facts=replay(events,True)
        require(facts['observed']==meter.observed and events['records'][-1][5:7]==
                [meter.estimate,meter.logical] and meter.charged+size+8*MIB<=CAP and
                bytes_used(oracle)==size and source==freeze(),
                'published budget or sources')
        emit(log,'PUBLISHED',role=role,files=files,proof=proof,timers=timers,measure=events,
             charged=meter.charged,logical=meter.logical,observed=meter.observed,
             estimate=meter.estimate,meter_summary=facts)
    except BaseException as exc:
        if not session.closed:
            session.aborted(exc)
        raise


def traces(ROOT,mode,source):
    CAP=CAPS[mode]
    raw=checked_bytes(ROOT/'wave.jsonl')
    rows=list(map(parse_entry,raw.splitlines()))
    require(len(raw)<8*MIB and rows[0]['mode']==mode and rows[0]['sources']==source and
            rows[0]['cap']==CAP and rows[0]['reserve']==RESERVE and rows[0]['calls_R']==0,'protocol')
    ids=[r['start']['attempt_id'] for r in rows if r['status']=='CALL']
    require(len(ids)==len(set(ids))==52,'artificial identities')
    done=[r for r in rows if r['status']=='PUBLISHED']
    require([r['role'] for r in done]==list(ROLES),'role order')
    for role,r in zip(ROLES,done):
        m=r['measure']
        size=bytes_used(ROOT/'generated'/role)
        admission(ROOT/role,role,m['limit'],m['reserve'],m['pending'],size,mode)
        facts=replay(m,True)
        require(m['mode']==mode and m['role']==role and m['oracle']==size and facts==r['meter_summary'] and facts['observed']==r['observed']
                and m['records'][-1][5:7]==[r['estimate'],r['logical']]
                and max(r['observed'],r['estimate'])==r['charged']<=m['limit'],'role statement')
    return rows


def previous(mode,source):
    ids=set()
    pins={}
    for earlier in MODES[:MODES.index(mode)]:
        path=TEMP/('candidate507_'+earlier+'_01')
        rows=list(map(parse_entry,checked_bytes(path/'wave.jsonl').splitlines()))
        require(len(rows)==62 and rows[-1]['status']=='SUCCESS' and
                rows[0]['name']==path.name and rows[0]['previous']==pins and
                rows[0]['sources']==source and rows[0]['calls_R']==0 and rows[0]['mode']==earlier,'incomplete predecessor')
        pins[earlier]=sha(path/'wave.jsonl')
        more={r['start']['attempt_id'] for r in rows if r['status']=='CALL'}
        require(len(more)==52 and not ids&more,'duplicate synthetic START')
        ids.update(more)
    return pins,ids


def run(mode):
    require(mode in MODES,'mode')
    CAP=CAPS[mode]
    ROOT=TEMP/('candidate507_'+mode+'_01')
    require(ROOT.parent==TEMP.resolve() and not os.path.lexists(ROOT),'one attempt')
    source=freeze()
    require(shutil.disk_usage(TEMP).free>2*CAP+RESERVE,'disk reserve')
    pins,ids=previous(mode,source)
    ROOT.mkdir()
    log=ROOT/'wave.jsonl'
    emit(log,'START',mode=mode,name=ROOT.name,sources=source,calls_R=0,cap=CAP,
         reserve=RESERVE,previous=pins)
    current=None
    try:
        for role in ROLES:
            current=dict(mode=mode,role=role,fields=list(FIELDS),records=[])
            require(shutil.disk_usage(ROOT).free>RESERVE+(2 if role=='author' else 1)*CAP,'role reserve')
            perform(ROOT,mode,role,source,current)
            current=None
        rows=traces(ROOT,mode,source)
        require(not ids&{r['start']['attempt_id'] for r in rows if r['status']=='CALL'},
                'non-unique synthetic IDs')
        result=review(ROOT,mode,source)
        require(freeze()==source and (pins,ids)==previous(mode,source),'method drift')
    except BaseException as exc:
        if current is not None:
            current['sha256']=digest(packed(current['records']))
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',
             reason=repr(exc),measure=current)
        raise
    emit(log,'SUCCESS',result=result)
    print(sha(log),result['maximum'])


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR']=str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,mode,num=sys.argv[1:]
    require(action=='run' and num=='01' and mode in MODES,'synthetic only')
    run(mode)
