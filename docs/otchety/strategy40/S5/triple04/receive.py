"""One receipt for the seven approved texts. No data folders, links or strategy imports."""
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from peer606.record import put

HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
ROOT=BASE.parents[2]
NAMES={
    'S5/report06/REPORT.md':'865462114',
    'S5/report06/PATH.md':'865462114',
    'S5/report06/REVISION.md':'865462114',
    'S5/REVISION06.md':'2157252d4',
    'S5/peer605/RESULT.md':'6c882e2ac',
    'S5/peer606/RESULT.md':'8404c08b0',
    'S6/JOINT06.md':None,
}
COUNT='51a2193543e01a2a39e7126892995b17299f7c72adf3b9989a66fcf511b3c1df'
SCOPE=dict(round='TRIPLE04',parts=['S605','S506','S606'],count=COUNT,
           S5=9743,S6=11287,N=21030)


def require(ok,where):
    if not ok:
        raise ValueError(where)


def digest(data):
    return sha256(data).hexdigest()


def validate(manifest):
    require(type(manifest) is dict and manifest.keys()==NAMES.keys(),'names')
    for key,rev in NAMES.items():
        row=manifest[key]
        require(set(row)=={'rev','sha'} and
                re.fullmatch('[a-f0-9]{9,40}',row['rev']) and
                re.fullmatch('[a-f0-9]{64}',row['sha']),'binding '+key)
        require(not rev or row['rev']==rev,'revision '+key)
    require(len({x['sha'] for x in manifest.values()})==7,'duplicates')


def read_both(name,rev):
    file=BASE/name
    require(file.resolve()==file and file.is_file(),'path '+name)
    spec=rev+':'+file.relative_to(ROOT).as_posix()
    return subprocess.check_output(['git','show',spec],cwd=ROOT),file.read_bytes()


def extract(blobs):
    # Decode only after every input and its copy have passed.
    texts={}
    tables={}
    for name,payload in blobs.items():
        text=payload.decode('utf-8')
        require(text.strip() and '\x00' not in text,'text '+name)
        lines=text.splitlines()
        texts[name]=text
        rows=[[i,s] for i,s in enumerate(lines,1) if s.lstrip().startswith('|')]
        tables[name]=dict(bytes=len(payload),lines=len(lines),rows=rows)
    return texts,tables


def once(path,manifest,method,fetch):
    validate(manifest)
    require(path.absolute()==path.resolve() and path.name=='joint01.jsonl','receipt')
    t0=perf_counter()
    with path.open('xb') as f:
        put(f,event='START',scope=SCOPE,pins=manifest,method=method)
        try:
            blobs={}
            for name in NAMES:
                row=manifest[name]
                git,copy=fetch(name,row['rev'])
                require(digest(git)==row['sha'] and copy==git,'digest '+name)
                blobs[name]=git
            texts,tables=extract(blobs)
        except BaseException as e:
            put(f,event='STOP',error=type(e).__name__,
                reason=str(e)[:160] if type(e) is ValueError else '',seconds=perf_counter()-t0)
            raise
        put(f,event='SUCCESS',result=tables,seconds=perf_counter()-t0)
    return digest(path.read_bytes()),texts


def journal(path,expected):
    raw=path.read_bytes()
    require(digest(raw)==expected,'receipt digest')
    a,b=map(json.loads,raw.splitlines())
    require(a['event']=='START' and b['event']=='SUCCESS' and
            a['calls']==b['calls']==0 and a['scope']==SCOPE,'terminal')
    validate(a['pins'])
    require(set(b['result'])==NAMES.keys(),'receipt names')
    for name,r in b['result'].items():
        ids=[i for i,line in r['rows'] if line.lstrip().startswith('|')]
        require(len(ids)==len(r['rows']) and ids==sorted(set(ids)) and
                all(1<=i<=r['lines'] for i in ids),'row labels '+name)
    return a,b['result']


def main(authorization):
    p=HERE/'grant01.json'
    require(p.resolve()==p,'grant path')
    grant=p.read_bytes()
    require(digest(grant)==authorization,'grant digest')
    decision=json.loads(grant)
    require(decision.keys()=={'pins','method','scope'} and decision['scope']==SCOPE,'scope')
    code=decision['method']
    require(set(code)=={'triple04/'+s for s in (
        'receive.py','METHOD.md','economy.py','test_triple04.py')} |
            {'peer606/record.py','peer606/invariants.py'},'method')
    for name,expected in code.items():
        q=HERE.parent/name
        require(q.resolve()==q and digest(q.read_bytes())==expected,'method '+name)
    sha,texts=once(HERE/'joint01.jsonl',decision['pins'],code,read_both)
    print('SUCCESS',sha,'0 CALL',flush=True)
    for name,text in texts.items():
        print('---',name)
        for i,line in enumerate(text.splitlines(),1):
            if line.strip() and not line.lstrip().startswith('|'):
                print(i,line)


if __name__=='__main__':
    _,token=sys.argv
    main(token)
