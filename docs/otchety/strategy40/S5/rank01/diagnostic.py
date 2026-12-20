"""Registry-locked, four-projection forensic check. Never load a score, market or strategy."""
from pathlib import Path
import io
import os
import re
import shutil
import signal
import sys
import subprocess
import pandas as pd

from rank01.order import audit,verdict,SELECT,RANK
from candidate.storage import TEMP,HERE,PLANNED,BASE,ROLES,NAMES,MIB,registry,directory,parse_entry
from candidate.storage import digest,checked_bytes,require
from control05_scores import emit

HOME = HERE/'rank01'
SYNTH = dict(cash='6c4d9010ed7664b126ace1617cc5c4fcdf6ba8ad4a72b23309869023de812725',
             positive='92b1b333bb1f2e65437afd4ca9f724c86d0f94715082d2fd36a03e80788e1963')
PROOF = '6afc25f8c84caeb1ae059175bf3b9a1619b085034fdcffa4450ad15ffa4db8ef'
COUNTS = 'a7e9ae5a86345828e0f9c9f5721fc782fbdef5110370795024e7f9d5e0fb44a7'
PAIR = 'bb6155aa4b5fdb2731c3d0efc0c45e92e68cfeacb17311b8bdbc7b553bc9ad74'
RUNS = dict(author='95620c9f288f4136d2da43ec0a4a60084ed4dbba71a2fdd9d4ddbcb7eba052d0',
            independent='2de2357a6337da23592f232c3cc6978d308e54ebb5b3f873d8ff017592bbccea')
TABLES = ('trades', RANK, SELECT,'dni')


def read(path,pin):
    require(path.resolve()==path,'symlink')
    raw = checked_bytes(path)
    require(digest(raw)==pin,'wrong pin')
    return raw


def binding():
    from candidate.check import current
    raw = read(HERE/'candidate/check02.jsonl',PROOF)
    require(current()==parse_entry(raw.splitlines()[0])['sources'],'candidate proof changed')
    return {p.name:digest(checked_bytes(p)) for p in [HOME/'METHOD.md',*HOME.glob('*.py')]}


def sealed(mode,role):
    if mode=='R':
        root = TEMP/('S501_'+role+'_01')
        raw = read(root/'run.jsonl',RUNS[role])
        rows = list(map(parse_entry,raw.splitlines()))
        require([r['status'] for r in rows]==['START','BOOT']+['CALL']*18+['PUBLISHED','SUCCESS']
                and rows[0]['proof']==PROOF,'role receipt')
        calls,pub,boot = rows[2:-2],rows[-2],rows[1]
        decision = read(HERE.parent/('S501_'+role+'_01.json'),rows[0]['grant'])
        require(pub['proof']['grant']==parse_entry(decision) and pub['proof']['sha']==rows[0]['grant'],
                'decision binding')
    else:
        root = TEMP/('candidate05_'+mode+'_02')
        raw = read(root/'wave.jsonl',SYNTH[mode])
        rows = list(map(parse_entry,raw.splitlines()))
        require(rows[0]['mode']==mode and rows[-1]['status']=='SUCCESS','fixture')
        ix = 1+22*ROLES.index(role)
        calls,pub,boot = rows[ix+3:ix+21],rows[ix+21],rows[ix+2]
    base = root/role
    starts = [c['start'] for c in calls]
    files = pub['files']
    require(pub['role']==role and pub['status']=='PUBLISHED' and len(files)==247 and
            tuple(s['name'] for s in starts)==PLANNED and len({s['attempt_id'] for s in starts})==18
            and all(s['role']==role and s['status']=='START' and s['run_id']==boot['run_id']
                    for s in starts),'registered calls')
    require(read(base/'attempts.csv',files['attempts.csv'])==registry(starts,mode) and
            all(c['status']=='CALL' and c['csv']==digest(registry(starts[:j],mode))
                for j,c in enumerate(calls,1)),'registry')
    if mode=='R':
        count = parse_entry(read(HERE.parent/'S501_COUNT_01.json',COUNTS))
        require(count['event']=='PASS' and count['current']==dict(S5=9499,S6=11109)
                and count['N']==20608,'counts')
        item, = [v for v in count['publications'] if v['role']==role and v['strategy']=='S5']
        require(item['ids']==[s['attempt_id'] for s in starts] and item['receipt']==RUNS[role],
                'registered IDs')
    return base,files,starts


def projection(inputs,i):
    base,files,starts = inputs
    prefix = 'selected/'+directory(starts[i])+'/primary/'
    frames = {}
    for key in TABLES:
        path = prefix+key+'.parquet'
        raw = read(base/path,files[path])
        columns = ['ticker','den'] if key=='dni' else None
        frames[key] = pd.read_parquet(io.BytesIO(raw),columns=columns,engine='pyarrow')
    return frames


def compare(mode):
    bundles = [sealed(mode,role) for role in ROLES]
    report = {}
    def check(a,b,size=False):
        result = audit(a,b,size)
        return dict(result,decision=verdict(result))
    for i,book in enumerate(NAMES):
        parts = [projection(side,i) for side in bundles]
        report[book] = check(*parts)
        if book==BASE:
            ref = parts
        if book=='E_REF':
            for j,role in enumerate(ROLES):
                report['size_'+role] = check(ref[j],parts[j],True)
    require(len(report)==20 and [sealed(mode,r) for r in ROLES]==bundles,'receipt drift')
    return report


def check(num):
    from rank01.demo import demonstrate
    log = HOME/('synth'+num+'.jsonl')
    before = binding()
    emit(log,'START',code=before,cases=SYNTH,proof=PROOF)
    try:
        job = subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
                              '--tb=short',str(HOME/'test_order.py')],stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT,text=True,timeout=60,cwd=HERE)
        require(not job.returncode and 'passed' in job.stdout,'tests')
        emit(log,'TEST',output=job.stdout)
        examples = demonstrate()
        emit(log,'DEMO',items={k:dict(e,decision=verdict(e)) for k,e in examples.items()})
        for case in SYNTH:
            emit(log,'AUDIT',mode=case,items=compare(case))
        require(before==binding(),'code drift')
    except BaseException as e:
        emit(log,'ERROR',reason=type(e).__name__)
        raise
    emit(log,'SUCCESS')
    print(digest(checked_bytes(log)))


def history(num,test,pin):
    require(num=='01' and re.fullmatch('[a-f0-9]{64}',pin),'scope')
    log = HOME/'diag01.jsonl'
    before = binding()
    rows = list(map(parse_entry,read(HOME/('synth'+test+'.jsonl'),pin).splitlines()))
    require([r['event'] for r in rows]==['START','TEST','DEMO','AUDIT','AUDIT','SUCCESS']
            and rows[0]['code']==before and rows[0]['cases']==SYNTH and rows[0]['proof']==PROOF
            and rows[2]['items']['cut']['decision']=='STOP_REMOVAL'
            and all(r['calls']==0 for r in rows),'test binding')
    emit(log,'START',code=before,proof=PROOF,counts=COUNTS,pair=PAIR,runs=RUNS,synthetic=pin)
    try:
        require(shutil.disk_usage(TEMP).free>1025*MIB,'space')
        failed = TEMP/'S501_pair_01.jsonl'
        first,end = map(parse_entry,read(failed,PAIR).splitlines())
        require(first['status']=='START' and first['proof']==PROOF and end['status']=='ERROR'
                and 'best5_ranking.barov' in end['reason'],'error identity')
        output = compare('R')
        read(failed,PAIR)
        require(before==binding() and len(str(output))<MIB//2,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=type(e).__name__)
        raise
    bad = [name for name,x in output.items() if x['decision'].startswith('STOP')]
    emit(log,'COMPLETE',items=output,blocked=bad)
    print(digest(checked_bytes(log)),len(bad))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    mode,num,*args = sys.argv[1:]
    require(mode in ('synthetic','diag') and re.fullmatch('[0-9]{2}',num),'scope')
    if mode=='synthetic':
        check(num)
    else:
        require(re.fullmatch('[0-9]{2}',args[0]),'synth version')
        history(num,*args)
