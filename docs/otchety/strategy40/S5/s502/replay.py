"""Read-only replay of three pinned artificial pairs, without trading callbacks."""
from itertools import combinations
from pathlib import Path
import re
import sys

from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s502 import smoke
from s502.coverage import CONTROLS,compare,head_to_head
from s502.engine import recover
from s502.reader import inspect
from s502.schema import DAY,NAMES,PAIR
from s502.storage import checked_bytes,digest,parse_entry,packed,PLANNED
from c104_artifacts import verify_table

PINS={
    'cash':'6cdca8d94057666dbea89db6c418c06e647ec9063e82bac5f2a55560fa4c6fef',
    'positive':'3abb117e90f913096420be13fd2ab99c10327a5bf3790f2e2b02dc26a71b3b0c',
    'matrix':'e229124ab16e4c961259a159e8775ef65367ada7f33a2f2e865868649d55e0d1'
}


def role_data(folder,mode,role,entries):
    proof=entries[1]['proof']
    views,source=inspect(folder,mode,role,proof,entries[3:-1])
    require(source['run_id']==entries[2]['run_id'],'source identity')
    def table(name,k):
        return verify_table(folder/'selected',views[name]['artifacts'][k])
    signals=recover(table('E_REF','context'),{k:table(k,'opportunity') for k in DAY})
    require(len(signals)==31042,'incomplete context')
    books={k:{field:table(k,field) for field in ('trades','requests')} for k in NAMES[1:]}
    record={}
    for prefix in ('','E_'):
        for idea,parent in CONTROLS.items():
            report=compare(signals,idea,books[prefix+idea],books[prefix+parent],bool(prefix))
            record[prefix+idea]=report
        for l,r in combinations(PAIR,2):
            record[prefix+l+'_'+r]=head_to_head(signals,books,l,r,prefix)
    return record


def replay(mode):
    require(mode in PINS and TEMP.resolve()==TEMP,'fixture only')
    root=TEMP/('candidate502_'+mode+'_01')
    data=checked_bytes(root/'wave.jsonl')
    require(digest(data)==PINS[mode] and root.resolve()==root,'fixture pin')
    source=smoke.freeze()
    events=list(map(parse_entry,data.splitlines()))
    require(len(events)==50 and events[-1]['status']=='SUCCESS' and events[0]['sources']==source,
            'input binding')
    result=smoke.review(root,mode,source)
    require(packed(result)==packed(events[-1]['result']) and result['maximum']==0,'pair drift')
    counts=result['execution']
    require(counts['buys']==(0 if mode=='cash' else 119) and
            all(len(x)==17 for x in result['roles'].values()),'REF check')
    results=[]
    ids=set()
    for i,role in enumerate(ROLES):
        entries=events[1+24*i:25+24*i]
        end=entries[-1]
        require(len(end['files'])==273 and sum(x.endswith('.parquet') for x in end['files'])==225
                and end['charged']<smoke.BUDGET and
                tuple(q['start']['name'] for q in entries[3:-1])==PLANNED,'fixture size')
        ids.update(q['start']['attempt_id'] for q in entries[3:-1])
        results.append(role_data(root/role,mode,role,entries))
    require(len(ids)==40 and results[0]==results[1],'coverage parity')
    counts={}
    for k,item in results[0].items():
        for part,r in item.items():
            classes=[r['coverage']]
            if r.get('always_high') is not None:
                classes.append(r['always_high'])
            for j,c in enumerate(classes):
                require((c['status']=='SUPPORTED')==(mode=='matrix'),'unexpected coverage '+k)
                counts[k+'_'+part+'_'+str(j)]=[c['weight'],*c['matched']]
    require(len(counts)==36,'incomplete coverage')
    return dict(name=mode,pin=PINS[mode],calls=40,files=546,tables=450,
                role_sha=digest(packed(results[0])),groups=counts),ids


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'number')
    log=HERE/'s502'/('replay'+num+'.jsonl')
    emit(log,'START',code=sha(Path(__file__)),pins=PINS)
    try:
        ids=set()
        for mode in PINS:
            evidence,subset=replay(mode)
            require(not ids&subset,'reused id')
            ids.update(subset)
            emit(log,'PAIR',proof=evidence)
            print(mode,flush=True)
        require(len(ids)==120,'total calls')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',original_calls=len(ids))
    print(sha(log))


if __name__=='__main__':
    run(sys.argv[1])
