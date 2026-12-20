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
from s506 import smoke,matrix02
from s506.admission import STAMP
from s506.publication import FOLDER,PLACEMENT,PLAN,projected
from s506.storage import (digest,parse_entry,checked_bytes,packed,require,TEMP,ROLES,HERE)

PRIOR = HERE/'candidate/check02.jsonl'
OLD = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
PINS=dict(cash='a0494e15b743afa1fa0d581a64bbb93bd700616af446cbed78d00c9480b58530',
          positive='6fd15d697c9b133eb3e2bbd130ff4a2b400926fe10efc202efe242bf1b027959',
          matrix='901020a3573d583ae0d24f154897b355d9a3e976f06a35f4762455c74d2e22cc')
AUDIT=HERE.parent/'audit_s506_disk.py'
EXTERNAL={
    'audit_s506_disk.py':'abe43e4df2f0528b4dc43a2e534bbd3ea190492a14cfb29454b6f6ad297ceda2',
    'audit_s506_matrix.py':'3b5f7ca5a755f08041f55fbde48dbb2819e91eed3d77c16e36dbab76fc9f62f7',
    'audit_s506_prefix.py':'f05c9c08dbfbdd218b9d580ea886c4d4c88e7867c29636d9734d58a15f4849c6',
    'audit_s506_plan.py':'7af18e7a2580799d29114e820473dd997688a429fd31b398c2ce7041327b6d78',
    'audit_s503.py':'412accdc756393e6def612e07e3403a0530b1d7cb2f3ac9192bacc06942f8853',
    'audit_s504.py':'6e3591aeacfab091e52afafa879f0cd326ebe4150f4ea115ada9269adf118560',
    'audit_c131.py':'2e76a4141a84e7fe86af290fb253f10c7f35ec5210ddf7f2404e23f50b99b7ee',
    'S5_BUDGET06.md':'306aa4460dca9c24c3e46ff53e8037ccaa8e4e0c25ba25d40864c59ba7edb898',
    'S5_BUDGET06_02.md':'e18873705b7e97e93b93094bbafe9bc17c9b1be167d1bb411b3cc0ba67e2a4a2',
    'S506_STORAGE_REVIEW.md':'9c230ef689213089060297bb9a3123d858da2fa6165060a82b8a9b2c4cec493b',
}
WITNESSES={'place01.jsonl':PLACEMENT,'estimate02.jsonl':PLAN,
           'estimate01.jsonl':'7dc4fbed8b4370141152a2daed1204ac9e9f9f5702b0da1c6513645e11f9a484',
           'schema01.jsonl':'017ce2b51281606589084fc2c1c4af2076a167b85e57de7dadcae4e0a88583b2',
           'prefix01.jsonl':matrix02.PREFIX}


def current():
    paths = [*sorted(FOLDER.glob('*.py')),*sorted(FOLDER.glob('*.md')),
             *(FOLDER/k for k in WITNESSES),*(HERE.parent/k for k in EXTERNAL),
             HERE.parent/'S605_COUNT_01.json',HERE/'report05/REVISION.md',HERE/'report05/PATH.md',
             HERE/'report05/VERIFY.md',HERE/'report05/REPORT.md',HERE/'RESULTS.csv',
             HERE/'JOINT05.md',PRIOR]
    pins = {str(p.relative_to(HERE.parent)):digest(checked_bytes(p)) for p in paths}
    require(EXTERNAL.items()<=pins.items() and all(pins['S5/s506/'+k]==v for k,v in WITNESSES.items()),
            'method changed')
    require(pins['S605_COUNT_01.json']==STAMP and pins['S5/candidate/check02.jsonl']==OLD,'previous receipt')
    require(pins['S5/RESULTS.csv']=='335be1bc09498d5bb0c1477502a9cb00538e14491ce440d87b1bf64bc55525bb'
            and pins['S5/JOINT05.md']=='1fba20deeb24bb930d52b9c1f019095bbb34a4579050cdcf0bfc0b4158909009',
            'S5 registry changed')
    return dict(control=ctrl.current(),source=smoke.freeze(),files=pins)


def location(num):
    require(re.fullmatch('[0-9]{2}',num) and TEMP.resolve()==TEMP and TEMP.is_dir(),'version')
    return FOLDER/('check'+num+'.jsonl')


def audit():
    trial = subprocess.run([sys.executable,'-B',str(AUDIT),PLACEMENT],cwd=HERE.parent,text=True,env=dict(os.environ,PYTHONHASHSEED='0'),
                           stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=300)
    require(trial.returncode==0,trial.stdout[-600:])
    return dict(output=trial.stdout,digest=digest(trial.stdout.encode()),tables=576,files=2088,
                allowance={role:sum(projected(role).values()) for role in ROLES})


def fixture(mode):
    require(mode in PINS,'fixture only')
    root=TEMP/('candidate506_'+mode+('_02' if mode=='matrix' else '_01'))
    log=root/'wave.jsonl'
    require(root.resolve()==root and digest(checked_bytes(log))==PINS[mode],'pair changed')
    rows=list(map(parse_entry,checked_bytes(log).splitlines()))
    source=smoke.freeze()
    if mode=='matrix':
        require(matrix02.traces(source,matrix02.method())==rows,'meter verification')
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
    seen = set(matrix02.history())
    require(len(seen)==51,'missing stopped attempts')
    yield 'PREFIX',dict(sha256=matrix02.PREFIX,journal=matrix02.WAVE,stopped=len(seen))
    for mode in PINS:
        item,ids = fixture(mode)
        require(not seen.intersection(ids),'repeated IDs')
        seen.update(ids)
        yield 'PAIR',item
    require(len(seen)==207,'IDs')


def command(work):
    return [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--tb=short',
            '--basetemp',str(work/'pytest'),str(HERE)]


def verify(proof):
    num = proof.stem[-2:]
    require(proof==location(num),'proof name')
    raw = checked_bytes(proof)
    rows = list(map(parse_entry,raw.splitlines()))
    require([q['status'] for q in rows]==['START','TEST','CONTROL','PLACEMENT','PREFIX','PAIR','PAIR','PAIR','PASS']
            and rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==num and
            rows[-1]['original_calls']==156 and rows[-1]['all_ids']==207 and all(q['calls_R']==0 for q in rows),'incomplete')
    ctrl.validate_logs(rows[1:2])
    args = rows[1]['command']
    work = Path(args[-2]).parent
    require(work.parent==TEMP and work.name.startswith('check506-') and args==command(work),'test scope')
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
        args = command(Path(tempfile.mkdtemp(dir=TEMP,prefix='check506-')))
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
    emit(proof,'PASS',calls_R=0,original_calls=156,all_ids=207,source_sha=digest(packed(before)))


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
