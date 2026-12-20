"""Verify the sealed inventory and restore one logical table at a time."""
from pathlib import Path
import re
from s506.storage import (Books, NAMES, PLANNED, registry, directory, forecast, SCOPE, BASE,
    require, Budget, checked_bytes, parse_entry, digest, canonical, packed, goals, limit)
from s506.pack import shared, unpack
from candidate.liquidity import audit
from s505.reserve import check
from wave05_run import inventory
from c104_artifacts import verify_completion,verify_table


def inspect(root,mode,role,proof,events):
    doc = root/'selected'
    require(Budget.recover(root) is None,'emergency record present')
    data = parse_entry(checked_bytes(doc/'provenance.json'))
    uid,h,meta = (data[k] for k in ('run_id','provenance_sha256','provenance'))
    require(re.fullmatch('[a-f0-9]{32}',uid) and h==digest(canonical(meta).encode())
            and meta==dict(role=role,mode=mode,ids=list(PLANNED),round='S5-06',proof=proof,
                           target_csv=goals(),synthetic=mode!='R'),'proof')
    boot = list(map(parse_entry,checked_bytes(root/'boot.jsonl').splitlines()))
    journal = checked_bytes(doc/'lifecycle.jsonl')
    rows = list(map(parse_entry,journal.splitlines()))
    require([e['status'] for e in boot]==['START','SUCCESS'] and
            [e['status'] for e in rows]==['RUN_START']+['START','SUCCESS']*len(NAMES)+['RUN_SUCCESS'] and
            all(e['run_id']==uid and e['role']==role and e['provenance_sha256']==h for e in boot+rows)
            and boot[1]['completion_sha256']==rows[-1]['completion_sha256'],'lifecycle')
    verify_completion(doc,journal,rows,True)
    result = checked_bytes(doc/'result.json')
    require(digest(result)==rows[-1]['result_sha256'],'scores')
    scores = parse_entry(result)
    raw = checked_bytes(doc/'sources.json')
    source = parse_entry(raw)
    require(source['role']==role and source['run_id']==uid,'source')
    starts = rows[1:-1:2]
    require(tuple(e['name'] for e in starts)==PLANNED and set(scores)==set(PLANNED)
            and checked_bytes(root/'attempts.csv')==registry(starts,mode),'registry')
    require(len(events)==len(NAMES) and len({s['attempt_id'] for s in starts})==len(NAMES),'count')
    due = forecast(role)
    summaries = {}
    for i,(start,end,item) in enumerate(zip(starts,rows[2:-1:2],events),1):
        key = start['name']
        sub = directory(start)
        name = key[len(SCOPE):]
        require(item['status']=='CALL' and item['start']==start and item['role']==role and
                item['csv']==digest(registry(starts[:i],mode)) and start['inputs']==digest(raw)
                and start['strategy']=='S5' and re.fullmatch('[a-f0-9]{32}',start['attempt_id']) and
                checked_bytes(doc/sub/'START.json')==packed(start) and
                end['manifest']==sub+'/manifest.json','call identity')
        blob = checked_bytes(doc/end['manifest'])
        require(digest(blob)==end['manifest_sha256'],'manifest')
        manifest = parse_entry(blob)
        require(all(start[k]==end[k]==manifest[k] for k in
                    ('attempt_id','run_id','strategy','inputs','name','provenance_sha256')),'attempt')
        view = manifest['views']['primary']
        require(canonical(view['metrics'])==canonical(scores[key]['primary']),'score binding')
        for k,r in view['artifacts'].items():
            require((name,k) in due and r['path']==sub+'/primary/'+k+'.parquet'
                    and 0<=r['rows']<=limit(name,k),'table envelope')
            del due[name,k]
            require(digest(checked_bytes(doc/r['path']))==r['sha256'],'table digest')
        summaries[name] = view
    require(not due,'missing table')
    return summaries,source


def restore(root,role,views):
    for name in NAMES:
        info = views[name]
        tables = {k:verify_table(root/'selected',r) for k,r in info['artifacts'].items()}
        if name==BASE:
            require(info['projection'] is None,'REF projection')
            common = shared(tables['positions'])
        else:
            tables['positions'] = unpack(common,tables.pop('vector'),info['projection'],role,name)
            ledger=audit(tables['trades'],tables['cash'])
            ledger['full_short']=check(tables['requests'],tables['trades'])
            require(info['metadata']['cash']==ledger,'cash')
        yield tables,info['metrics']
