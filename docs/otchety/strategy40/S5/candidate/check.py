"""Reproduce the two synthetic cases, all guard tests and the prior control receipt."""
from pathlib import Path
import os
import re
import signal
import subprocess
import sys
import tempfile

import wave05_check as ctrl
from candidate import livecheck as wave
from candidate.storage import (digest,parse_entry,checked_bytes,PLANNED,NAMES,packed,
                               require,TEMP,ROLES,HERE)
from r05_replay import emit

CASES = ('cash','positive')
FOLDER = HERE/'candidate'
CONTROL = HERE/'check05_04.jsonl'


def current():
    return dict(control=ctrl.current(),candidate=wave.freeze(),
                tests={p.name:digest(checked_bytes(p)) for p in FOLDER.glob('test_*.py')},
                previous=digest(checked_bytes(CONTROL)))


def location(num):
    require(re.fullmatch('[0-9]{2}',num) and TEMP.resolve()==TEMP and TEMP.is_dir(),'version')
    return FOLDER/('check'+num+'.jsonl')


def paths(mode,num):
    require(mode in CASES,'mode')
    return TEMP/('candidate05_'+mode+'_'+num), FOLDER/(mode+num+'.jsonl')


def prior():
    ctrl.verify_proof(CONTROL)
    return digest(checked_bytes(CONTROL))


def witness(mode,num,create):
    root,copy = paths(mode,num)
    require(root.resolve()==root,'synthetic root')
    if create:
        wave.run(root,mode)
    raw = checked_bytes(root/'wave.jsonl')
    if create:
        with copy.open('xb') as f:
            require(f.write(raw)==len(raw),'copy')
            f.flush()
            os.fsync(f.fileno())
    require(checked_bytes(copy)==raw,'synthetic journal copy')
    rows = list(map(parse_entry,raw.splitlines()))
    require(len(rows)==46 and rows[0]['status']=='START' and rows[-1]['status']=='SUCCESS','status')
    pubs = {}
    for i,role in enumerate(ROLES):
        entries = rows[1+22*i:23+22*i]
        pub = entries[-1]
        keys = pub['files']
        require(len(keys)==247 and sum(k.endswith('.parquet') for k in keys)==203
                and pub['charged']<wave.BUDGET and pub['role']==role and
                tuple(e['start']['name'] for e in entries[3:-1])==PLANNED and
                all(e['start']['status']=='START' for e in entries[3:-1]),'synthetic role')
        pubs[role] = dict(charged=pub['charged'],observed=pub['observed'],calls=18,tables=203,
                          files=len(keys))
    result = rows[-1]['result']
    count = 0 if mode=='cash' else 119
    require(result['ref']['tables']==20 and result['ref']['max_abs_table_delta']<=2.e-12
            and result['maximum']<=2.e-12 and
            result['execution']==dict(events=count,orders=count,buys=count) and
            set(result['roles'])==set(ROLES) and all(len(v)==17 for v in result['roles'].values())
            and set(result['books'])==set(NAMES[1:]) and
            all((q['trades']==0)==(count==0) for q in result['books'].values()),'synthetic parity')
    wave.verify(root,mode)
    return dict(mode=mode,name=copy.name,sha256=digest(raw),roles=pubs,execution=result['execution'],
                maximum=result['maximum'],books=len(result['books'])+1)


def verify(proof):
    num = proof.stem[-2:]
    require(proof==location(num),'proof name')
    rows = list(map(parse_entry,checked_bytes(proof).splitlines()))
    require([e['status'] for e in rows]==['START','TEST','CONTROL','PAIR','PAIR','PASS'] and
            rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==num and
            rows[-1]['integrations']==dict(cash=1,positive=1),'incomplete')
    ctrl.validate_logs(rows[1:2])
    before = current()
    require(before==rows[0]['sources'] and rows[-1]['source_sha']==digest(packed(before))
            and rows[2]['sha256']==before['previous']==prior(),'binding')
    for mode,event in zip(CASES,rows[3:5]):
        require(witness(mode,num,False)==event['item'],'pair drift')
    require(before==current(),'changed while checking')
    return before


def run(num):
    proof = location(num)
    require(not any(os.path.lexists(p) for p in [proof,*(q for mode in CASES for q in paths(mode,num))]),
            'scope reused')
    before = current()
    emit(proof,'START',mode='SYNTHETIC',version=num,sources=before)
    try:
        work = Path(tempfile.mkdtemp(dir=TEMP,prefix='candidate-check-'))
        args = [sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','--tb=short',
                '--basetemp',str(work/'pytest'),str(HERE)]
        task = subprocess.run(args,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,timeout=600)
        emit(proof,'TEST',test='pytest',command=args,exit=task.returncode,output=task.stdout,
             digest=digest(task.stdout.encode()))
        print(task.stdout[-700:],flush=True)
        require(task.returncode==0,'tests')
        ctrl.validate_logs([parse_entry(checked_bytes(proof).splitlines()[1])])
        emit(proof,'CONTROL',sha256=prior())
        for mode in CASES:
            item = witness(mode,num,True)
            emit(proof,'PAIR',item=item)
            print(item,flush=True)
        require(before==current(),'source drift')
    except BaseException as exc:
        emit(proof,'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(proof,'PASS',integrations=dict(positive=1,cash=1),source_sha=digest(packed(before)))
    verify(proof)
    print(digest(checked_bytes(proof)))


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,num = sys.argv[1:]
    require(action in ('run','verify'),'action')
    if action=='run':
        run(num)
    else:
        verify(location(num))
        print(digest(checked_bytes(location(num))))
