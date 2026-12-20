"""One reproducible fixture-only CHECK for the S5 CTRL and REF pair."""
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

from r05_adapter import PROJECT, HERE, SOURCE, FINANCE, require
from r05_replay import sha, emit, TEMP
from wave05_run import run, verify, freeze
from wave05_store import (PLAN, GIB, parse_entry, checked_bytes,
                          digest, LIMITS, packed)
from c104_provenance import source_closure

PAIR_MODES = ('cash','positive')
WITNESSES = [('r05_replay.py','ref05_01','REF_SYNTHETIC.jsonl'),
             ('r05_input_check.py','input05_01','INPUT_SYNTHETIC.jsonl'),
             ('capital05_run.py','capital05_01','CAPITAL_SYNTHETIC.jsonl'),
             ('r05_rate_check.py','rate05_01','RATE_SYNTHETIC.jsonl'),
             ('ctrl05_run.py','ctrl05_02','CTRL_SYNTHETIC.jsonl')]


def current():
    refs = freeze()
    seeds = [Path(__file__).resolve(), HERE/'wave05_admission.py', HERE/'CHECK_LIMITS.md',
             HERE/'CHECK_PROTOCOL.md', HERE.parent/'R_INPUTS.md', LIMITS,
             *sorted(HERE.glob('test_*.py')), *sorted(FINANCE.glob('c_*.py'))]
    for code, _, witness in WITNESSES:
        seeds.extend([HERE/code,HERE/witness])
    paths = source_closure(seeds, [HERE,SOURCE,FINANCE])
    for path in paths:
        refs['files'][str(path.relative_to(PROJECT.parent))] = digest(checked_bytes(path))
    return refs


def pairs(version,create):
    path = HERE/f'sample05_{version}.jsonl'
    root = TEMP/('sample05_'+version)
    mode,num = version.split('_')
    require(mode in PAIR_MODES and re.fullmatch('[0-9]{2}',num),'pair')
    if create:
        run(root,mode)
        with path.open('xb') as f:
            data = checked_bytes(root/'wave.jsonl')
            require(f.write(data)==len(data),'proof copy')
            f.flush()
            os.fsync(f.fileno())
    raw = checked_bytes(path)
    require(raw==checked_bytes(root/'wave.jsonl'),'journal copy')
    rows = list(map(parse_entry,raw.splitlines()))
    require(rows[0]['name']==root.name and rows[-1]['status']=='SUCCESS','incomplete pair')
    for role, begin in [('author',5),('independent',9)]:
        boot, first, second, pub = rows[begin:begin+4]
        require(boot['role']==pub['role']==role and boot['run_id']==pub['summary']['run_id']
                and pub['meta']['role']==role and pub['meta']['synthetic'] is True
                and pub['meta']['proof']['method']==digest(packed(rows[0]['sources']))
                and pub['charged']<GIB and len(pub['files'])==88
                and sum(k.endswith('.parquet') for k in pub['files'])==76,'role proof')
        require(tuple(e['start']['name'] for e in (first,second))==PLAN and
                all(e['start']['run_id']==boot['run_id'] and e['start']['role']==role
                    and e['start']['status']=='START' for e in (first,second)), 'attempt order')
    result = verify(root,mode)
    ref = result['ref']
    require(ref['orders']==ref['events']==ref['buys']==(119 if mode=='positive' else 0)
            and ref['tables']==20 and ref['max_abs_table_delta']<=2.e-12
            and result['ctrl']['maximum']<=2.e-12 and len(result['ctrl']['views'])==4
            and set(result['hashes'])=={'author','independent'}
            and all(len(d)==17 for d in result['hashes'].values()), 'pair result')
    return dict(name=path.name,sha256=digest(raw),counts=ref,mode=mode)


def validate_logs(rows):
    for row,name in zip(rows,['pytest',*(x[0] for x in WITNESSES)]):
        require(row['test']==name and row['exit']==0 and row['digest']==digest(row['output'].encode()),
                'test failed')
        if name=='pytest':
            require(re.search(r'\b(\d+) passed',row['output']) and 'failed' not in row['output'],
                    'test completion')


def verify_proof(proof):
    require(proof.parent==HERE and re.fullmatch('check05_[0-9]{2}[.]jsonl',proof.name),'CHECK location')
    rows = list(map(parse_entry,checked_bytes(proof).splitlines()))
    require([r['status'] for r in rows]==['START']+['TEST']*(1+len(WITNESSES))+['PAIR']*2+['PASS']
            and rows[0]['mode']=='SYNTHETIC' and rows[0]['version']==proof.stem[-2:],'CHECK')
    before = current()
    require(before==rows[0]['sources'] and rows[-1]['source_sha']==digest(packed(before))
            and rows[-1]['integrations']=={'positive':1,'cash':1},'stale CHECK')
    validate_logs(rows[1:-3])
    for mode,event in zip(PAIR_MODES,rows[-3:-1]):
        require(pairs(mode+'_'+rows[0]['version'],False)==event['item'],'pair changed')
    require(before==current(),'changed while checking')
    return before


def check(version):
    require(re.fullmatch('[0-9]{2}',version) and TEMP.resolve()==TEMP,'new version')
    TEMP.mkdir(parents=True,exist_ok=True)
    proof = HERE/f'check05_{version}.jsonl'
    require(not os.path.lexists(proof) and all(
        not os.path.lexists(base/('sample05_'+mode+'_'+version+suffix))
        for mode in PAIR_MODES for base,suffix in [(TEMP,''),(HERE,'.jsonl')]),'new paths')
    before = current()
    emit(proof,'START',mode='SYNTHETIC',version=version,sources=before)
    try:
        work = Path(tempfile.mkdtemp(dir=TEMP,prefix='check05-'))
        tasks = [('pytest',['-m','pytest','-q','-p','no:cacheprovider','--tb=short',
                            '--basetemp',str(work/'pytest'),str(HERE)])]
        for code,name,witness in WITNESSES:
            require(sha(HERE/witness)==sha(TEMP/name/'wave.jsonl'),'old synthetic journal drift '+name)
            tasks.append((code,[code,'verify',name]))
        for name,args in tasks:
            command = [sys.executable,'-B',*args]
            p = subprocess.run(command,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                               text=True,timeout=600)
            emit(proof,'TEST',test=name,command=command,exit=p.returncode,output=p.stdout,
                 digest=digest(p.stdout.encode()))
            require(p.returncode==0,name+' '+p.stdout[-800:])
            print(name,p.stdout[-100:],flush=True)
        validate_logs(list(map(parse_entry,checked_bytes(proof).splitlines()))[1:])
        for mode in PAIR_MODES:
            result = pairs(mode+'_'+version,True)
            emit(proof,'PAIR',item=result)
            print(result,flush=True)
        require(current()==before,'CHECK drift')
    except BaseException as exc:
        emit(proof,'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(proof,'PASS',integrations=dict(positive=1,cash=1),source_sha=digest(packed(before)))
    verify_proof(proof)
    print(sha(proof))


if __name__ == '__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    action,num = sys.argv[1:]
    require(re.fullmatch('[0-9]{2}',num) and action in ('run','verify'),'usage')
    if action=='run':
        check(num)
    else:
        path = HERE/f'check05_{num}.jsonl'
        verify_proof(path)
        print(sha(path))
