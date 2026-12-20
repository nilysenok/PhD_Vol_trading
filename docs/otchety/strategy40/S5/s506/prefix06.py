"""Read-only prefix and cost reconstruction for a single failed artificial publication."""
from pathlib import Path
import os

from control05_scores import emit
from s506.storage import (MIB,PLANNED,TEMP,ROLES,Budget,checked_bytes,digest,parse_entry,
                          directory,registry,require,packed)
from wave05_run import inventory
from c131_budget import META,SLOT

HERE=Path(__file__).resolve().parent
ROOT=TEMP/'candidate506_matrix_01'
PIN='0752c86acf9260bf01f51f7f5641350f53a2b0c05e58b096a91f37b2aafec783'


def footprint(root):
    files=inventory(root)
    dirs=[p for p in root.rglob('*') if p.is_dir()]
    stats=[(root/f).stat() for f in files]
    return files,dict(files=len(files),dirs=len(dirs),logical=sum(s.st_size for s in stats),
        allocated=sum(s.st_blocks*512 for s in stats),directory_bytes=sum(p.stat().st_blocks*512 for p in dirs),
        parquet=sum(k.endswith('.parquet') for k in files),digest=digest(packed(files)))


def audit(wave,role):
    dest=ROOT/role
    complete=role=='author'
    files,stats=footprint(dest)
    original,oracle=footprint(ROOT/'generated'/role)
    cap=256*MIB-8*MIB-oracle['logical']
    unit=os.statvfs(dest).f_frsize
    ops={k:[(dest/k).stat().st_size] for k in files}
    records={}
    for path in ('boot.jsonl','selected/lifecycle.jsonl'):
        lines=checked_bytes(dest/path).splitlines(keepends=True)
        records[path]=list(map(parse_entry,lines))
        ops[path]=list(map(len,lines))
    boot=records['boot.jsonl']
    steps=records['selected/lifecycle.jsonl']
    calls=[r for r in wave if r.get('role')==role and r['status']=='CALL']
    n=26 if complete else 25
    require(len(calls)==n and [r['status'] for r in boot]==(['START','SUCCESS'] if complete else ['START']),
            'attempts')
    require([r['status'] for r in steps]==['RUN_START']+['START','SUCCESS']*(n-int(not complete))
            +(['RUN_SUCCESS'] if complete else ['START']),'sequence')
    starts=[r for r in steps if r['status']=='START']
    require(tuple(s['name'] for s in starts)==PLANNED[:n],'call order')
    registry_path='attempts.csv'
    ops[registry_path]=[]
    prior=b''
    for i,(r,receipt) in enumerate(zip(starts,calls),1):
        content=registry(starts[:i],'matrix')
        sub='selected/'+directory(r)
        require(content.startswith(prior) and receipt['start']==r and digest(content)==receipt['csv']
                and files[sub+'/START.json']==digest(packed(r)) and r['role']==role and
                r['run_id']==boot[0]['run_id'] and r['inputs']==files['selected/sources.json'],
                'bound start')
        ops[registry_path].append(len(content)-len(prior))
        prior=content
        if complete or i<n:
            end=steps[2*i]
            require(end['manifest']==directory(r)+'/manifest.json' and end['attempt_id']==r['attempt_id']
                    and files['selected/'+end['manifest']]==end['manifest_sha256'],'end signature')
        else:
            require(not (dest/sub/'primary').exists() and [p.name for p in (dest/sub).iterdir()]
                    ==['START.json'],'pending write')
    require(digest(prior)==files[registry_path],'receipt')
    estimate=(1+stats['dirs'])*META
    for k,parts in ops.items():
        require(sum(parts)==(dest/k).stat().st_size,'size')
        estimate+=sum((b+unit-1)//unit*unit+META for b in parts)+unit*(len(parts)-1)
    margin=SLOT+2*META
    headroom=cap-margin-10*MIB-META
    result=dict(tree=stats,oracle=oracle,unit=unit,limit=cap,estimate=estimate,remaining=10*MIB,
                margin=margin,observed=None,starts=n,completed=n-int(not complete))
    emergency=Budget.recover(dest)
    if complete:
        receipt,=[e for e in wave if e['status']=='PUBLISHED']
        require(receipt['role']==role and receipt['files']==files and emergency is None and
                receipt['charged']==max(estimate,receipt['observed']) and
                receipt['logical']==stats['logical'],'published')
        result.update(observed=receipt['observed'],charged=receipt['charged'])
    else:
        require(emergency['status']=='ERROR' and emergency['attempt_id']==starts[-1]['attempt_id']
                and emergency['prefix_sha256']==files['selected/lifecycle.jsonl'],'emergency proof')
        result.update(slot=emergency,after_slot=estimate+margin,next_max= headroom,
                      observed_if_role=(headroom//unit+1)*unit if estimate<=headroom else None,
                      free_below_if_volume=9472*MIB+10*MIB+margin+META)
    require(inventory(dest)==files and inventory(ROOT/'generated'/role)==original,'drift')
    return result,{r['attempt_id'] for r in starts}


def run():
    journal=HERE/'prefix01.jsonl'
    before={n:digest(checked_bytes(HERE/n)) for n in ('prefix06.py','PREFIX.md')}
    emit(journal,'START',code=before,wave=PIN,mode='matrix',num='01')
    try:
        log=ROOT/'wave.jsonl'
        raw=checked_bytes(log)
        require(digest(raw)==PIN,'wrong journal')
        records=list(map(parse_entry,raw.splitlines()))
        require(len(records)==60 and records[0]['status']=='START' and records[0]['mode']=='matrix'
                and records[-1]['status']=='ERROR' and 'disk budget exhausted' in records[-1]['reason'],
                'wrong terminal')
        seen=set()
        for role in ROLES:
            result,ids=audit(records,role)
            require(not seen&ids and len(ids)==result['starts'],'identifiers')
            seen.update(ids)
            emit(journal,'ROLE',role=role,**result)
        require(checked_bytes(log)==raw and all(digest(checked_bytes(HERE/k))==v for k,v in before.items()),
                'binding')
    except BaseException as e:
        emit(journal,'ERROR',reason=repr(e))
        raise
    emit(journal,'VERIFIED',starts=len(seen))
    print(digest(checked_bytes(journal)))


if __name__=='__main__':
    run()
