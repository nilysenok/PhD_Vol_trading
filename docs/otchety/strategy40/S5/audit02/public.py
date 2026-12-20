"""Audit signed aggregate tables only, after export is approved. No market imports."""
import os
import json
from pathlib import Path
import sys
import re
from aggregate import load,compare,read,digest,HERE,S5


def verify(pin,release,count):
    root=S5/'report02'
    source=read(root/'published502_R_01.jsonl',pin)
    start,end=map(json.loads,source.splitlines())
    item=json.loads(read(root/'release01.json',release))
    require=start['approval']==release and start['scope']==item and item['count']==count
    if not require:
        raise ValueError('release mismatch')
    act=json.loads(read(S5.parent/'S502_COUNT_01.json',count))
    if act['N']!=item['N'] or act['N']!=sum(act['current'].values()) or act['event']!='PASS':
        raise ValueError('count mismatch')
    if set(start['code'])!={'cuts.py','export.py','test_cuts_s502.py'}:
        raise ValueError('publisher')
    for name,p in start['code'].items():
        read(root/name,p)
    tables=load('R',pin)
    result=compare(tables,'R')
    if source!=read(root/'published502_R_01.jsonl',pin):
        raise ValueError('report drift')
    return result


def run(num,pin,release,count):
    if not re.fullmatch('[0-9]{2}',num) or not all(re.fullmatch('[a-f0-9]{64}',s) for s in (pin,release,count)):
        raise ValueError('pins')
    target=HERE/('review'+num+'.jsonl')
    with target.open('x') as out:
        def log(event,**fields):
            print(json.dumps(dict(event=event,calls=0,**fields),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        code={q:digest((HERE/q).read_bytes()) for q in ('aggregate.py','public.py')}
        log('START',code=code,sha=pin,count=count,release=release)
        try:
            result=verify(pin,release,count)
            for name,p in code.items():
                read(HERE/name,p)
        except BaseException as e:
            log('ERROR',reason=repr(e))
            raise
        log('SUCCESS',**result)
        print(result)
    print(digest(target.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(*sys.argv[1:])
