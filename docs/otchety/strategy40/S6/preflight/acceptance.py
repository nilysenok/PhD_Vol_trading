"""One reproducible, generated-only preflight CHECK. Does not grant an historical role."""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from envelope import TEMP, HERE, ROLES, PROJECT, sha, require
from forecast import journal
from bridge import context, run, DIAP, ALL, packed
from c131_budget import checked_bytes, parse_entry
from bridge import REF_TABLES, KEYS


def verify_pair(path,kind,freeze):
    events = list(map(parse_entry,checked_bytes(path).splitlines()))
    require([e['event'] for e in events]==['START','FROZEN','FIXTURES']+
            ['SETUP_START','SETUP_DONE']*2+(['BOOT']+['CALL']*8+['PUBLISHED'])*2+
            ['REFERENCE','REFERENCE','MATCH','PASS'],'wave lifecycle')
    require(events[0]['scope']=='generated' and events[0]['kind']==kind and
            events[1]['context']==freeze and events[-1]['context_sha']==sha(packed(freeze)),'source proof')
    for role in ROLES:
        rows = [e for e in events if e.get('role')==role]
        require([e['event'] for e in rows]==['SETUP_START','SETUP_DONE','BOOT']+
                ['CALL']*8+['PUBLISHED','REFERENCE'],'role order')
        starts = [e['start'] for e in rows if e['event']=='CALL']
        require(tuple(e['name'] for e in starts)==ALL and len(set(e['attempt_id'] for e in starts))==8
                and all(e['run_id']==rows[2]['run'] and e['role']==role and e['status']=='START'
                        for e in starts),'start binding')
        ref = rows[-1]
        require(set(ref['witness'])=={*REF_TABLES,*('c105_'+k for k in KEYS)}
                and ref['synthetic_originals'] is True and
                all(re.fullmatch('[a-f0-9]{64}',v) for v in ref['witness'].values()),'C118 byte witnesses')
        require(ref['max_abs']<=2e-12 and ref['tables']==13 and
                ref['orders']==ref['filled']==(238 if kind=='positive' else 0),'REF replay')
        require(len(rows[-2]['files'])==265 and rows[-2]['charged']<2**30,'saved set')
    for tag,n in [('books',217),('analysis',15)]:
        r = events[-2][tag]
        require(r['tables']==n and r['status']=='PASS' and r['max_abs']<=2e-12,'comparison')
    require(events[-2]['analysis']['gates']==87 and events[-2]['books']['position_arrays']==187,
            'book counts')


def verify_proof(proof):
    rows = list(map(parse_entry,checked_bytes(proof).splitlines()))
    require([r['event'] for r in rows]==['START','TESTS','TESTS','TESTS','PAIR','PAIR','PASS'],
            'incomplete CHECK')
    freeze = context()
    require(rows[0]['context']==freeze and rows[-1]['context_sha']==sha(packed(freeze)),'stale CHECK')
    for row,name in zip(rows[1:4],('native','local','load_audit')):
        require(row['name']==name and row['exit']==0 and row['digest']==sha(row['log'].encode()),
                'failed test log')
        if name!='load_audit':
            require(re.search(r'\b(\d+) passed',row['log']) and 'failed' not in row['log'],'test completion')
    for item,kind in zip(rows[4:6],('cash','positive')):
        name = proof.stem+'-'+kind+'.jsonl'
        require(item['name']==name and sha(checked_bytes(HERE/name))==item['digest'],'pair pin')
        verify_pair(HERE/name,kind,freeze)
    require(rows[-1]['integration']=={'C131_BOTH_CASH_PASS':1,'C131_BOTH_POSITIVE_PASS':1},
            'integration count')


def check(proof):
    require(proof.parent==HERE and re.fullmatch('check[0-9]{2}[.]jsonl',proof.name),'CHECK path')
    TEMP.mkdir(parents=True,exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=TEMP,prefix='tests-'))
    start = time.monotonic()
    with proof.open('xb') as f:
        emit = journal(f)
        before = context()
        emit('START',scope='generated',context=before)
        try:
            tests = sorted((DIAP/'tests/diap').glob('test_*131*.py'))
            framework = ['-m','pytest','-q','-p','no:cacheprovider','--tb=short']
            tasks = [('native',DIAP,framework+list(map(str,tests))+['--basetemp',str(work/'native')]),
                     ('local',PROJECT,framework+[str(HERE/'test_bridge.py'),str(HERE/'test_guards.py'),
                             '--basetemp',str(work/'local')]),
                     ('load_audit',PROJECT,[str(HERE.parents[1]/'S5/s6_load_audit.py')])]
            for name,cwd,args in tasks:
                cmd = [sys.executable,'-B',*args]
                proc = subprocess.run(cmd,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,timeout=900)
                emit('TESTS',name=name,command=cmd,log=proc.stdout,exit=proc.returncode,
                     digest=sha(proc.stdout.encode()))
                require(proc.returncode==0,name+' '+proc.stdout[-700:])
                print(name,proc.stdout[-140:],flush=True)
            integrations = {}
            for kind in ('cash','positive'):
                path = HERE/(proof.stem+'-'+kind+'.jsonl')
                run(kind,path)
                verify_pair(path,kind,before)
                integrations['C131_BOTH_'+kind.upper()+'_PASS'] = 1
                emit('PAIR',name=path.name,digest=sha(checked_bytes(path)))
                print(kind,'PASS',flush=True)
            require(context()==before,'CHECK source drift')
            emit('PASS',integration=integrations,elapsed=time.monotonic()-start,context_sha=sha(packed(before)))
        except BaseException as e:
            emit('INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e))
            raise
    verify_proof(proof)
    print(sha(checked_bytes(proof)))


if __name__=='__main__':
    check(Path(sys.argv[1]).absolute())
