"""One reproducible fixture-only receipt. No new trading callbacks or access to R."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import candidate.check as prior
import wave05_check as ctrl
from r05_replay import emit
from s507 import smoke,external
from s507 import recovery
from s507.admission import STAMP
from s507.publication import FOLDER,PLACEMENT,PLAN,projected
from s507.storage import (digest,parse_entry,checked_bytes,packed,require,TEMP,ROLES,HERE)

PRIOR = HERE/'candidate/check02.jsonl'
OLD = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
PINS=external.WAVES
WITNESSES={'place01.jsonl':PLACEMENT,'estimate01.jsonl':PLAN}
FIXED={
    'S606_COUNT_01.json':STAMP,
    'S5/candidate/check02.jsonl':OLD,
    'S5/RESULTS.csv':'2b71669df6869656d0817a09dc61d8db9f97810d7ff77126a1741d4352dfe446',
    'S5/TRIPLE04.md':'59749e0e02c104be1f2434c84c62714c3226edb033f73c48cd736fd0aa3a29a0',
    'S5/TRIPLE04_NOTE.md':'724aa9566b492cc1eeebf61a610c3558b4327b73f2d5e5d85498b4b30426bdd0',
    'S5/REVISION06.md':'310280d162203e5ec47969771919670c45417138c04eb0122e4936c5cd271de1',
    **external.PINS,**{'S5/s507/'+k:v for k,v in WITNESSES.items()}
}


def expected():
    return dict(pairs=PINS,files=FIXED,method=external.BIND,stop=recovery.STOP,package=recovery.ZERO)


def current():
    paths=[*sorted(FOLDER.glob('*.py')),*sorted(FOLDER.glob('*.md')),
           *(HERE.parent/k for k in FIXED),
           *(HERE/'report06'/(k+'.md') for k in ('REPORT','PATH','REVISION','VERIFY'))]
    paths.extend(HERE.parent/k for k in recovery.EXPECTED if k.endswith('.jsonl'))
    pins={str(p.relative_to(HERE.parent)):digest(checked_bytes(p)) for p in paths}
    require(FIXED.items()<=pins.items(),'source changed')
    old_step=expected()
    old_step.pop('stop')
    old_step.pop('package')
    origins=recovery.bind(old_step,pins)
    source=smoke.freeze()
    require(digest(packed(source))==external.BIND,'wave binding')
    return dict(control=ctrl.current(),source=source,files=pins,prior_check=origins)


def location(num):
    require(num=='02' and TEMP.resolve()==TEMP and TEMP.is_dir(),'version')
    return FOLDER/('check'+num+'.jsonl')


def audit():
    summaries=external.verify()
    return dict(replay=summaries,tables=576,files=2088,
                allowance={role:sum(projected(role).values()) for role in ROLES})


def fixture(mode):
    require(mode in PINS,'fixture only')
    root=TEMP/('candidate507_'+mode+'_01')
    log=root/'wave.jsonl'
    require(root.resolve()==root and digest(checked_bytes(log))==PINS[mode],'pair changed')
    rows=list(map(parse_entry,checked_bytes(log).splitlines()))
    source=smoke.freeze()
    previous=dict(list(PINS.items())[:list(PINS).index(mode)])
    require(rows[0]['previous']==previous and smoke.traces(root,mode,source)==rows,'meter verification')
    summary=smoke.review(root,mode,source)
    ids=[e['start']['attempt_id'] for e in rows if e['status']=='CALL']
    require(len(rows)==62 and rows[-1]['status']=='SUCCESS' and packed(rows[-1]['result'])==packed(summary)
            and len(ids)==len(set(ids))==52 and digest(checked_bytes(log))==PINS[mode],'coverage proof')
    return dict(name=mode,journal=PINS[mode],original=len(ids),roles=summary['roles'],
                coverage=summary['coverage'],maximum=summary['maximum']),ids


def witness():
    prior.verify(PRIOR)
    yield 'CONTROL',dict(sha256=OLD)
    yield 'PLACEMENT',audit()
    seen = set()
    for mode in PINS:
        item,ids = fixture(mode)
        require(not seen.intersection(ids),'repeated IDs')
        seen.update(ids)
        yield 'PAIR',item
    require(len(seen)==156,'IDs')


def command(work):
    return [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--tb=short',
            '--basetemp',str(work/'pytest'),str(HERE)]


def verify(proof):
    num = proof.stem[-2:]
    require(proof==location(num),'proof name')
    raw = checked_bytes(proof)
    rows = list(map(parse_entry,raw.splitlines()))
    require([q['status'] for q in rows]==['START','BOUND','TEST','CONTROL','PLACEMENT','PAIR','PAIR','PAIR','PASS']
            and rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==num and
            rows[-1]['original_calls']==156 and rows[-1]['all_ids']==156 and all(type(q['calls_R']) is int and q['calls_R']==0 for q in rows),'incomplete')
    require(rows[0]['expected']==expected(),'protocol')
    ctrl.validate_logs(rows[2:3])
    args = rows[2]['command']
    work = Path(args[-2]).parent
    require(work.parent==TEMP and work.name.startswith('check507-') and args==command(work),'test scope')
    before = current()
    require(before==rows[1]['sources'] and rows[-1]['source_sha']==digest(packed(before)),'binding')
    comparison = list(witness())
    require(packed(comparison)==packed([(q['status'],q['item']) for q in rows[3:-1]]),'witness')
    require(before==current() and checked_bytes(proof)==raw,'changed while checking')
    return before


def run(num):
    proof = location(num)
    require(not os.path.lexists(proof),'scope reused')
    emit(proof,'START',mode='SYNTHETIC',version=num,expected=expected(),calls_R=0)
    try:
        before=current()
        emit(proof,'BOUND',sources=before,calls_R=0)
        args = command(Path(tempfile.mkdtemp(dir=TEMP,prefix='check507-')))
        task = subprocess.run(args,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,timeout=900)
        emit(proof,'TEST',test='pytest',command=args,exit=task.returncode,output=task.stdout,
             digest=digest(task.stdout.encode()),calls_R=0)
        print(task.stdout[-700:],flush=True)
        require(task.returncode==0,'tests')
        ctrl.validate_logs([parse_entry(checked_bytes(proof).splitlines()[2])])
        for status,item in witness():
            emit(proof,status,item=item,calls_R=0)
            print(status,item.get('name',''),flush=True)
        require(before==current(),'source drift')
    except BaseException as exc:
        emit(proof,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc),calls_R=0)
        raise
    emit(proof,'PASS',calls_R=0,original_calls=156,all_ids=156,source_sha=digest(packed(before)))


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,num = sys.argv[1:]
    require(action in ('run','verify'),'action')
    path = location(num)
    if action=='run':
        run(num)
    else:
        verify(path)
    print(action,digest(checked_bytes(path)))
