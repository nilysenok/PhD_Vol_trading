"""Plan the entire generated publication in memory, before writing any table."""
import os
import resource
import sys
import time
import json
from pathlib import Path

from envelope import (HERE, KRUGI, TEMP, ROLES, WEEK, DAYS, RAW, STD, inventory,
                      limit, require, serialize, sha)

sys.path.insert(0,str(KRUGI))
from c131_budget import GIB, META, SLOT
from c131_storage import BLOCK, patch_bytes

# 32 service files and 32 directories plus journal growth, SHA list, recovery and report.
SERVICE = 16*1024**2
MARGIN = SLOT+2*META


def produce(role):
    previous, hashes, buf, entries = {}, {}, [], []
    unit = os.statvfs(TEMP).f_frsize
    for tag, fields in inventory(role):
        raw, schema = serialize(tag, fields)
        digest = sha(raw)
        full = (len(raw)+unit-1)//unit*unit
        cost = full
        src = None
        if tag[2]=='positions':
            key = sha(raw[:BLOCK]),schema
            src = previous.setdefault(key,len(buf))
            if src!=len(buf):
                cost = min(cost,patch_bytes(buf[src],raw))
        else:
            src = hashes.setdefault(digest,len(buf))
            if src!=len(buf):
                cost = 0
                raw = buf[src]
        entries.append(dict(key='/'.join(tag),rows=limit(*tag),sha=digest,logical=len(raw),
                            clone=src if src!=len(buf) else None,charge=cost+META,full=full+META))
        buf.append(raw)
    return entries,buf


def plan(role, entries):
    extra = SERVICE+MARGIN
    return dict(role=role, logical=sum(r['logical'] for r in entries), service=SERVICE,
                margin=MARGIN, without_clone=sum(r['full'] for r in entries)+extra,
                reserved=sum(r['charge'] for r in entries)+extra,files=len(entries),
                rows=sum(r['rows'] for r in entries), clones=sum(r['clone']!=None for r in entries),
                entries=entries)


def signature():
    paths = [HERE/name for name in ('forecast.py','envelope.py','LIMITS.md','LIMITS2.md',
                                    'wave-schemas.json','wave-positive-02.jsonl')]
    paths += [KRUGI/name for name in ('c131_budget.py','c131_storage.py','c131_api.md',
                                      'c131_analysis_api.md','revision_time_storage.md')]
    paths += [KRUGI/'c131_generated_descriptors.json']
    paths += [KRUGI.parents[3]/'scripts/diap'/name for name in
              ('c_posle.py','c_dvizhok.py','c_signaly.py','c_ispolnenie.py')]
    return {p.name:sha(p.read_bytes()) for p in paths}


def journal(stream):
    def emit(event,**values):
        entry = (json.dumps(dict(event=event,**values),sort_keys=True,separators=(',',':'))+'\n').encode()
        require(stream.write(entry)==len(entry),'journal write')
        stream.flush()
        os.fsync(stream.fileno())
    return emit


def run(output):
    now = time.monotonic()
    with output.open('xb') as f:
        emit = journal(f)
        pins = signature()
        emit('START',inputs=pins,week=WEEK,days=DAYS,raw=RAW,standard=STD,limit=GIB)
        try:
            ok = True
            for role in ROLES:
                entries, data = produce(role)
                result = plan(role,entries)
                emit('FORECAST',**result)
                ok &= result['reserved']<=GIB
                print(role,result['reserved'],result['without_clone'],flush=True)
                del data
            require(signature()==pins,'source drift')
            emit('FIT' if ok else 'OVER_LIMIT',elapsed=time.monotonic()-now,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit('ERROR',error=repr(e))
            raise


if __name__=='__main__':
    dest = Path(sys.argv[1]).absolute()
    require(dest.parent==HERE and dest.suffix=='.jsonl','local proof only')
    run(dest)
