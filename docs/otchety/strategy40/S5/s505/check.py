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
from s505 import smoke
from s505.admission import STAMP
from s505.publication import FOLDER,PLACEMENT,PLAN,projected
from s505.storage import (digest,parse_entry,checked_bytes,packed,require,TEMP,ROLES,HERE)

PRIOR = HERE/'candidate/check02.jsonl'
OLD = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
PINS = dict(cash='ae247ada450e8ba73e2d0e4f123cf7d9e6cb33c571a5a01b3bbe0b058f23140f',
            positive='1380b31277f663a6d841288fa38c5456947dd904b21f48b54a7f48d11ba99cbd',
            matrix='92e2bbc8946519aa2ab79e5f90070b840ae17fa256f4521dcf0d921f4cf8de8e')
AUDIT = HERE.parent/'audit_s505_disk.py'


def current():
    paths = [*sorted(FOLDER.glob('*.py')),*sorted(FOLDER.glob('*.md')),AUDIT,
             HERE.parent/'audit_c131.py',HERE.parent/'audit_s505.py',
             HERE.parent/'audit_s505_plan.py',HERE.parent/'S5_BUDGET05.md',
             HERE.parent/'S604_COUNT_01.json',HERE/'report04/REVISION.md',HERE/'report04/PATH.md',
             HERE/'report04/VERIFY.md',HERE/'report04/REPORT.md',HERE/'RESULTS.csv',
             HERE/'REVISION03.md',HERE/'JOINT03.md',PRIOR,
             FOLDER/'place01.jsonl',FOLDER/'estimate01.jsonl']
    pins = {str(p.relative_to(HERE.parent)):digest(checked_bytes(p)) for p in paths}
    require([pins[k] for k in ('S604_COUNT_01.json','S5/candidate/check02.jsonl','S5/s505/place01.jsonl',
            'S5/s505/estimate01.jsonl')]==[STAMP,OLD,PLACEMENT,PLAN],'pins')
    require(pins['audit_s505.py']=='1ec5eb74291b6b4a53f1991bd6bd01f6b4790d4723e91e9193170a8ee9d233ac'
            and pins['audit_s505_plan.py']=='15675c3dcde282e7e562f63a2210100f0b32f79917f4f0156b7ad3095a079865'
            and pins['audit_s505_disk.py']=='d337337d70085a24a5eb1c85627493a4bc97ecba47aaec1e982f60b1ad41a995'
            and pins['S5_BUDGET05.md']=='d84dbc86098885901cca35e212252b9880384e3cf1ed6d52c84803a35fc128ef',
            'unreviewed verification')
    require(pins['S5/RESULTS.csv']=='a2c4d557681fbb0c0ac982cc37717e72edf9d2c683b1c2bd0ef2010c17a52a05',
            'S5 registry changed')
    return dict(control=ctrl.current(),source=smoke.freeze(),files=pins)


def location(num):
    require(re.fullmatch('[0-9]{2}',num) and TEMP.resolve()==TEMP and TEMP.is_dir(),'version')
    return FOLDER/('check'+num+'.jsonl')


def audit():
    trial = subprocess.run([sys.executable,'-B',str(AUDIT),PLACEMENT],cwd=HERE,text=True,
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
    require(trial.returncode==0,trial.stdout[-600:])
    return dict(output=trial.stdout,digest=digest(trial.stdout.encode()),tables=576,files=2088,
                allowance={role:sum(projected(role).values()) for role in ROLES})


def fixture(mode):
    require(mode in PINS,'fixture only')
    root=TEMP/('candidate505_'+mode+'_01')
    log=root/'wave.jsonl'
    require(root.resolve()==root and digest(checked_bytes(log))==PINS[mode],'pair changed')
    rows=list(map(parse_entry,checked_bytes(log).splitlines()))
    source=smoke.freeze()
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
    require([q['status'] for q in rows]==['START','TEST','CONTROL','PLACEMENT','PAIR','PAIR','PAIR','PASS']
            and rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==num and
            rows[-1]['original_calls']==156 and all(q['calls_R']==0 for q in rows),'incomplete')
    ctrl.validate_logs(rows[1:2])
    args = rows[1]['command']
    work = Path(args[-2]).parent
    require(work.parent==TEMP and work.name.startswith('check505-') and args==command(work),'test scope')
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
        args = command(Path(tempfile.mkdtemp(dir=TEMP,prefix='check505-')))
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
    emit(proof,'PASS',calls_R=0,original_calls=156,source_sha=digest(packed(before)))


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
