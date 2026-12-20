"""Supplemental integrity assessment. An observed mismatch in original ordinal ranks remains FAIL."""
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from candidate.admission import Grant,receipt
from candidate.livecheck import compatible,inspect,saved,reference,parity,evening,same_sign
from candidate.numbers import reconcile
from candidate.storage import TEMP,HERE,ROLES,NAMES,BASE,checked_bytes,digest,parse_entry,require,MIB
from candidate.storage import directory_sync,packed
from capital05_audit import compare_books,size_only
from r05_adapter import DIAP
from control05_scores import emit
from rank01.diagnostic import SYNTH,PROOF,COUNTS,PAIR,RUNS,binding as diagnostic_code
from key01.link import link,validate,RANK

HOME = HERE/'key02'
FAILURE = '26dd2600d6938b8945ded2d539bd3b9f14ff549024b12ee2eb4cb38cdd5dfd2a'
CHECK = HERE/'candidate/check02.jsonl'
DIAG = 'e7303d2beecbedccfc588df044084e1bf16d32a425a504c9a35bed5bb45d0d5e'
SAMPLE = '29c9f6d3e44932191ff3176b79eb86e411d7692ca7a96e03d07220d02914b104'
RESERVE = 1024*MIB
LIMIT = 16*MIB
KEYS = set(NAMES)|{'size_'+r for r in ROLES}


def code():
    return {str(p.relative_to(HERE)):digest(checked_bytes(p)) for p in
            [HOME/'METHOD.md',*HOME.glob('*.py'),HERE/'key01/METHOD.md',*(HERE/'key01').glob('*.py')]}


def load(path,pin):
    blob = checked_bytes(path)
    require(path.resolve()==path and digest(blob)==pin,'pinned record')
    if path.suffix=='.json':
        return [parse_entry(blob)]
    require(path.suffix=='.jsonl','receipt type')
    return list(map(parse_entry,blob.splitlines()))


def synthetic(mode,role):
    from wave05_run import inventory
    root = TEMP/('candidate05_'+mode+'_02')
    rows = load(root/'wave.jsonl',SYNTH[mode])
    require(rows[0]['mode']==mode and rows[-1]['status']=='SUCCESS','artificial journal')
    j = 1+22*ROLES.index(role)
    entries = rows[j:j+22]
    base = root/role
    require(entries[-1]['files']==inventory(base),'synthetic tree')
    views,source = inspect(base,mode,role,entries[1]['proof'],entries[3:-1])
    require(source['run_id']==entries[2]['run_id'],'run identity')
    oracle = root/'generated'/role
    return base,views,source,oracle/'C118',oracle/'writer'


def decision(pin):
    path = HOME/'act02.json'
    event, = load(path,pin)
    proof = event['synthetic']
    require(event==dict(scope='S501',review='supplement',attempt='02',failure=FAILURE,decision='GO',calls=0,
           proof=PROOF,runs=RUNS,pair=PAIR,diag=DIAG,counts=COUNTS,code=code(),synthetic=proof)
           and set(proof)=={'num','sha'} and re.fullmatch('[0-9]{2}',proof['num']),'decision')
    rows = load(HOME/('synth'+proof['num']+'.jsonl'),proof['sha'])
    require([e['event'] for e in rows]==['START','TEST','CASE','CASE','SUCCESS'] and
           rows[0]['code']==event['code'] and rows[0]['proof']==PROOF and
           all(e['calls']==0 for e in rows),'synthetic proof')
    for case,mode in zip(rows[2:4],SYNTH):
        require(case['mode']==mode and case['result']['strict_order']=='PASS','synthetic order')
        confirm(TEMP/('key05_synth_'+proof['num'])/mode,case['result']['links'])
    return event


def historical(role):
    grant = Grant(role,'01',CHECK)
    journal = receipt(grant)
    require(grant.proof_sha==PROOF and digest(checked_bytes(grant.root/'run.jsonl'))==RUNS[role],
            'publication')
    base = grant.root/role
    views,source = inspect(base,'R',role,grant.evidence(),journal[2:-2])
    require(source['run_id']==journal[1]['run_id'],'run identity')
    return base,views,source,DIAP/'data/run'/f'diap_c118_{role}_01'/'selected',None


def preliminary(mode):
    test = load(HERE/'rank01/synth01.jsonl',SAMPLE)
    require(test[0]['code']==diagnostic_code() and test[-1]['event']=='SUCCESS','diagnostic binding')
    if mode=='R':
        start,end = load(TEMP/'S501_pair_01.jsonl',PAIR)
        require(start['status']=='START' and end['status']=='ERROR' and start['proof']==PROOF,'prior failure')
        start,end = load(HERE/'rank01/diag01.jsonl',DIAG)
        require(start['code']==test[0]['code'] and start['runs']==RUNS and start['counts']==COUNTS and
                end['event']=='COMPLETE' and end['blocked']==[],'diag identity')
        first,failed = load(HERE/'key01/supplement01.jsonl',FAILURE)
        require(first['event']=='START' and failed['event']=='ERROR' and failed['reason']=='JSONDecodeError',
                'prior terminal')
        count, = load(HERE.parent/'S501_COUNT_01.json',COUNTS)
        require(count['event']=='PASS' and count['N']==20608 and count['current']==dict(S5=9499,S6=11109),
                'count')
    else:
        end, = [e for e in test if e.get('mode')==mode and e['event']=='AUDIT']
    require(set(end['items'])==KEYS,'diagnostic coverage')
    return end['items']


def confirm(folder,links):
    require(set(links)==KEYS and folder.resolve()==folder and
            {p.name for p in folder.iterdir()}=={k+'.i32' for k in links},'map inventory')
    for k,item in links.items():
        raw = checked_bytes(folder/(k+'.i32'))
        require(len(raw)==item['rows']*12 and digest(raw)==item['sha256'],'map digest')


class Publication:
    def __init__(self,root):
        require(root.resolve()==root and root.parent==TEMP and not os.path.lexists(root),'new directory')
        require(shutil.disk_usage(TEMP).free>RESERVE+LIMIT,'reserve')
        self.used = MIB
        root.mkdir()
        directory_sync(TEMP)
        self.root = root

    def append(self,mode,name,a,b,item,size):
        blob,info = link(a,b,size,item)
        folder = self.root/mode
        if not folder.exists():
            folder.mkdir()
            directory_sync(self.root)
        filename = folder/(name+'.i32')
        require(self.used+len(blob)+4096<=LIMIT and shutil.disk_usage(folder).free>RESERVE+len(blob),
                'before map')
        with filename.open('xb') as f:
            require(f.write(blob)==len(blob),'short write')
            f.flush()
            os.fsync(f.fileno())
        directory_sync(folder)
        self.used += max(len(blob),filename.stat().st_blocks*512)+4096
        require(self.used<=LIMIT and shutil.disk_usage(folder).free>RESERVE,'charged')
        data = checked_bytes(filename)
        require(data==blob and validate(data,a[RANK],b[RANK])==info['moved'],'map replay')
        return info


def complementary(book):
    # The complete best5_ranking is checked by link, both ranks are recorded separately.
    return {k:v for k,v in book[0].items() if k!=RANK},book[1]


def verify(mode,publication):
    stamps = preliminary(mode)
    readers,inputs,hashes = [],[],{}
    for role in ROLES:
        base,views,source,prior,writer = historical(role) if mode=='R' else synthetic(mode,role)
        hashes[role] = reference(base,prior,views[BASE],source,writer)
        require(len(hashes[role])==17,'reference proof count')
        inputs.append(source['inputs'])
        readers.append(saved(base,role,views))
    refs = [next(g) for g in readers]
    common = parity((*refs[0],inputs[0]),(*refs[1],inputs[1]))
    counts = evening(refs[0][0])
    require(counts==evening(refs[1][0]),'REF')
    ceiling = 0.
    summary,links = {},{}
    for key in NAMES:
        books = refs if key==BASE else [next(g) for g in readers]
        links[key] = publication.append(mode,key,books[0][0],books[1][0],stamps[key],False)
        if key==BASE:
            continue
        if key=='E_REF':
            for j,role in enumerate(ROLES):
                name = 'size_'+role
                links[name] = publication.append(mode,name,refs[j][0],books[j][0],stamps[name],True)
        books = [(compatible(t),v) for t,v in books]
        same_sign(books[0][1],books[1][1])
        ceiling = max(ceiling,compare_books(*(complementary(q) for q in books)))
        for (tables,score),(base,_) in zip(books,refs):
            if key=='E_REF':
                size_only(compatible(base),tables)
            reduced = reconcile(tables)
            require(reduced['removed']==score['removed_best5'],'trim')
        summary[key] = dict(trades=len(books[0][0]['trades']),removed=reduced['removed'])
    require(all(next(g,None) is None for g in readers),'extra books')
    for role in ROLES:
        if mode=='R':
            g = Grant(role,'01',CHECK)
            receipt(g)
            require(digest(checked_bytes(g.root/'run.jsonl'))==RUNS[role],'changed receipt')
        else:
            synthetic(mode,role)
    require(preliminary(mode)==stamps,'diagnostic drift')
    confirm(publication.root/mode,links)
    order = 'FAIL' if any(r['moved'] for r in links.values()) else 'PASS'
    return dict(links=links,ref=common,execution=counts,maximum=ceiling,roles=hashes,books=summary,
                strict_order=order,advance=False)


def run(test,num,pin=None):
    require(re.fullmatch('[0-9]{2}',num),'version')
    real = test=='supplement'
    require((real and num=='02' and re.fullmatch('[0-9a-f]{64}',pin)) or
            (test=='synth' and pin is None),'scope')
    before = code()
    approval = decision(pin) if real else None
    log = HOME/(test+num+'.jsonl')
    root = TEMP/('key05_'+test+'_'+num)
    start = time.monotonic()
    emit(log,'START',code=before,proof=PROOF,approval=approval,pin=pin,diag_synth=SAMPLE)
    try:
        if not real:
            job = subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',
                          '--tb=short',str(HERE/'key01/test_link.py'),str(HOME/'test_load.py'),str(HERE/'rank01/test_order.py')],
                         stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60,cwd=HERE)
            require(not job.returncode and 'passed' in job.stdout,'tests')
            emit(log,'TEST',output=job.stdout)
        pub = Publication(root)
        for mode in (('R',) if real else SYNTH):
            out = verify(mode,pub)
            emit(log,'CASE',mode=mode,result=out)
        require(log.stat().st_size<MIB//2 and code()==before and
                (not real or approval==decision(pin)),'binding')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',reason=type(exc).__name__)
        raise
    emit(log,'SUCCESS',charged=pub.used,seconds=time.monotonic()-start,advance=False)
    print(digest(checked_bytes(log)),pub.used)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
