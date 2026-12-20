"""Synthetic full chain; no real source location is available to this executable."""
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys

import numpy as np
import pandas as pd

from s506.storage import (Books,NAMES,PLANNED,MIB,MODES,BASE,HERE,Budget,checked_bytes,
                               digest,parse_entry,packed,canonical,require,TEMP,ROLES)
from s506.engine import Engine
from s506.fixture import generate
from s506 import proof as evidence
from s506.reader import inspect,restore as saved
from candidate.numbers import reconcile
from s502.finance import compare_campaigns
from capital05_audit import compare_books,size_only
from r05_adapter import PROJECT,fingerprints
from r05_projection import pinned
from r05_restore import restore,metadata118
from r05_replay import emit,parity,sha
from wave05_run import inventory,freeze as control,_descriptors
from wave05_store import REF
from wave05_review import reference,evening,same_sign

FOLDER = HERE/'s506'
BUDGET = 256*MIB


def freeze():
    from s502.smoke import freeze as old
    source=old()
    names=['engine.py','fixture.py','artificial.py','rights.py','pack.py',
           'storage.py','reader.py','smoke.py','schema.py','author.py','peer.py','coverage.py',
           'grid.py','proof.py','../s505/reserve.py','test_calendar_s506.py',
           'test_rights_s506.py','test_grid_s506.py','test_groups_s506.py','../s503/schema.py',
           '../s504/prefix.py','../s504/settle.py','../s504/coverage.py','../s504/schema.py']
    pins={
        '../CARD06.md':'2338188bf996298e72bd9c9f9424496fe7e45f530116775571a5c3befa88ba2b',
        '../POWER06.md':'13828450dece3a02340c1047f29955c7688b2ba52dd878636747ee45d4456800',
        '../CONTRAST06.md':'8e12518b54e0226a0f254600d2182d1fc062b0dd2e053c69f16347b2d387d3bb',
        '../DECISION06.md':'7f6104a083b3e4dde360423258da1e6a06903929187a881bcbcf5556b8dd8c80',
        '../../S506_REVIEW.md':'2a2992f336a59dd9b2dc819b05f63f34e8734fdf65d5be668df6104971d9c208',
        '../../S6/peer506/REVIEW.md':'5162fa2a9a3b024c5c6f8b1967010ba6e0815da4fd50ed4d3b474572cf748d16',
    }
    source['s506']={name:sha(FOLDER/name) for name in [*names,*pins]}
    require(all(source['s506'][k]==v for k,v in pins.items()),'review')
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


def run_role(root,mode,role,source):
    log = root/'wave.jsonl'
    folder = root/role
    oracle = root/'generated'/role
    emit(log,'SETUP',role=role)
    proof = dict(pins=generate(oracle.parent,role,mode),method=digest(packed(source)))
    allowance = BUDGET-bytes_used(oracle)-8*MIB
    require(allowance>16*MIB,'oracle size')
    emit(log,'OPEN',role=role,proof=proof)
    folder.mkdir()
    budget = Budget(folder,limit=allowance,reserve=9472*MIB,pending=BUDGET if role=='author' else 0)
    def gate():
        require(root.resolve()==root and root.parent==TEMP and mode in MODES and
                root.name.startswith('candidate506_'+mode+'_') and oracle.resolve()==oracle,'scope')
    session = Books(budget,role,mode,proof)
    try:
        emit(log,'BOOT',role=role,run_id=session.uid,boot=sha(session.boot))
        timers=dispatch(session,(oracle/'M10',oracle/'1734',oracle/'C118'),proof,gate,log)
        gate()
        files = inventory(folder)
        budget.check()
        require(bytes_used(oracle)+budget.charged<BUDGET,'role budget')
        emit(log,'PUBLISHED',role=role,files=files,proof=proof,timers=timers,
             charged=budget.charged,logical=budget.logical,observed=budget.observed)
    except BaseException as exc:
        if not session.closed:
            session.aborted(exc)
        raise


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


def run(root,mode):
    require(shutil.disk_usage(TEMP).free>3*BUDGET+9232*MIB,'reserve')
    source = freeze()
    require(root==TEMP/(root.name) and root.resolve()==root and mode in MODES and
            re.fullmatch("candidate506_"+mode+"_[0-9]{2}",root.name),"scope")
    root.mkdir()
    log = root/'wave.jsonl'
    emit(log,'START',mode=mode,name=root.name,sources=source,calls_R=0,cap=BUDGET,reserve=9472*MIB)
    try:
        for role in ROLES:
            run_role(root,mode,role,source)
        result = review(root,mode,source)
        require(freeze()==source,'source drift')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',result=result)
    print(sha(log),result['maximum'])


def verify(root,mode):
    source = freeze()
    end = parse_entry(checked_bytes(root/'wave.jsonl').splitlines()[-1])
    require(end['status']=='SUCCESS' and canonical(end['result'])==canonical(review(root,mode,source))
            and source==freeze(),'verification failed')
    print(sha(root/'wave.jsonl'))


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,mode,num=sys.argv[1:]
    require(re.fullmatch('[0-9]{2}',num) and mode in MODES and action in ('run','verify')
            and TEMP.resolve()==TEMP,'synthetic only')
    (run if action=='run' else verify)(TEMP/('candidate506_'+mode+'_'+num),mode)
