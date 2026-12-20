"""One reproducible fixture-only receipt. No new trading callbacks or access to R."""
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

import candidate.check as prior
import wave05_check as ctrl
from r05_replay import emit
from s503 import replay,smoke
from s503.admission import STAMP
from s503.publication import FOLDER,PLACEMENT,PLAN,projected
from s503.storage import (digest,parse_entry,checked_bytes,packed,require,TEMP,ROLES,HERE)

PRIOR = HERE/'candidate/check02.jsonl'
OLD = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
REPLAY = 'a0e2f8c818111f324c4b7469c9bdb078c4a4ffd9c296615a7ee61ac09b9a097d'
AUDIT = HERE.parent/'audit_s503_disk.py'


def current():
    paths = [*sorted(FOLDER.glob('*.py')),*sorted(FOLDER.glob('*.md')),AUDIT,
             HERE.parent/'audit_c131.py',HERE.parent/'audit_s503.py',
             HERE.parent/'S603_COUNT_01.json',HERE/'report02/REVISION.md',HERE/'report02/PATH.md',
             HERE/'report02/VERIFY.md',HERE/'report02/REPORT.md',HERE/'RESULTS.csv',
             PRIOR,*(FOLDER/k for k in ('place01.jsonl','estimate01.jsonl','replay01.jsonl'))]
    pins = {str(p.relative_to(HERE.parent)):digest(checked_bytes(p)) for p in paths}
    require([pins[k] for k in ('S603_COUNT_01.json','S5/candidate/check02.jsonl','S5/s503/place01.jsonl',
            'S5/s503/estimate01.jsonl','S5/s503/replay01.jsonl')]==[STAMP,OLD,PLACEMENT,PLAN,REPLAY],'pins')
    require(pins['S5/RESULTS.csv']=='97c049b0f359e63fccec1e4a7e7557dd1d9d58761de8fdebac195df877df2682',
            'S5 registry changed')
    return dict(control=ctrl.current(),source=smoke.freeze(),files=pins)


def location(num):
    require(re.fullmatch('[0-9]{2}',num) and TEMP.resolve()==TEMP and TEMP.is_dir(),'version')
    return FOLDER/('check'+num+'.jsonl')


def audit():
    trial = subprocess.run([sys.executable,'-B',str(AUDIT),PLACEMENT],cwd=HERE,text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
    require(trial.returncode==0,trial.stdout[-600:])
    return dict(output=trial.stdout,digest=digest(trial.stdout.encode()),tables=534,files=1938,
                allowance={role:sum(projected(role).values()) for role in ROLES})


def witness():
    source = checked_bytes(FOLDER/'replay01.jsonl')
    require(digest(source)==REPLAY,'replay changed')
    log = list(map(parse_entry,source.splitlines()))
    require([q['event'] for q in log]==['START','PAIR','PAIR','PAIR','SUCCESS'] and
            log[0]['pins']==replay.PINS and log[0]['code']==digest(checked_bytes(FOLDER/'replay.py'))
            and all(q['calls']==0 for q in log) and log[-1]['original_calls']==144,'replay proof')
    prior.verify(PRIOR)
    yield 'CONTROL',dict(sha256=OLD)
    yield 'PLACEMENT',audit()
    seen = set()
    for mode,event in zip(replay.PINS,log[1:4]):
        item,ids = replay.replay(mode)
        require(not seen.intersection(ids) and len(ids)==48 and item==event['proof'],'fixture mismatch')
        seen.update(ids)
        yield 'PAIR',item
    require(len(seen)==144,'IDs')


def command(work):
    return [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--tb=short',
            '--basetemp',str(work/'pytest'),str(HERE)]


def verify(proof):
    num = proof.stem[-2:]
    require(proof==location(num),'proof name')
    raw = checked_bytes(proof)
    rows = list(map(parse_entry,raw.splitlines()))
    require([q['status'] for q in rows]==['START','TEST','CONTROL','PLACEMENT','PAIR','PAIR','PAIR','PASS']
            and rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==num and
            rows[-1]['original_calls']==144 and all(q['calls_R']==0 for q in rows),'incomplete')
    ctrl.validate_logs(rows[1:2])
    args = rows[1]['command']
    work = Path(args[-2]).parent
    require(work.parent==TEMP and work.name.startswith('check503-') and args==command(work),'test scope')
    before = current()
    require(before==rows[0]['sources'] and rows[-1]['source_sha']==digest(packed(before)),'binding')
    comparison = list(witness())
    require(comparison==[(q['status'],q['item']) for q in rows[2:-1]],'witness')
    require(before==current() and checked_bytes(proof)==raw,'changed while checking')
    return before


def run(num):
    proof = location(num)
    require(not os.path.lexists(proof),'scope reused')
    before = current()
    emit(proof,'START',mode='SYNTHETIC',version=num,sources=before,calls_R=0)
    try:
        args = command(Path(tempfile.mkdtemp(dir=TEMP,prefix='check503-')))
        task = subprocess.run(args,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,timeout=900)
        emit(proof,'TEST',test='pytest',command=args,exit=task.returncode,output=task.stdout,
             digest=digest(task.stdout.encode()),calls_R=0)
        print(task.stdout[-700:],flush=True)
        require(task.returncode==0,'tests')
        ctrl.validate_logs([parse_entry(checked_bytes(proof).splitlines()[1])])
        for status,item in witness():
            emit(proof,status,item=item,calls_R=0)
            print(status,item.get('name',''),flush=True)
        require(before==current(),'source drift')
    except BaseException as exc:
        emit(proof,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc),calls_R=0)
        raise
    emit(proof,'PASS',calls_R=0,original_calls=144,source_sha=digest(packed(before)))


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
