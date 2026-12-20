"""Read-only replay of three pinned artificial pairs, without trading callbacks."""
from itertools import combinations
from pathlib import Path
import re
import sys

from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s503 import smoke
from s503.coverage import evaluate
from s503.engine import recover
from s503.reader import inspect
from s503.schema import DAY,NAMES,PAIRS
from s503.storage import checked_bytes,digest,parse_entry,packed,PLANNED
from c104_artifacts import verify_table

PINS={
    'cash':'e6ab0e74aaa954af3762193c9d8fc21e6247aca07748e61a2662cba08ca7ba47',
    'positive':'0ee149e15ed4cf09aefed032244f782e4610bf62243df211c32dc7faa2387c28',
    'matrix':'986807066b7f5a338d33507c51a5943cfddb316a15cae1321d985849ca930202'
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
    if mode=='matrix':
        check_matrix(signals,books)
    return evaluate(signals,books)


def check_matrix(signals,books):
    from collections import Counter
    from s503.artificial import cases
    from r05_adapter import PAPERS
    # Expected counts are analytic, without using the generator's word selector.
    pattern=Counter()
    for d,t,n in cases():
        for i,p in enumerate(PAPERS):
            cfg=(n+i)%20
            item=signals[d,p]
            f=item.facts
            require(f.t==t and f.zone==1 and f.depth==1 and item.windows.count('Q')==1,'first window')
            got={k for k,v in item.decisions.items() if v.status=='ELIGIBLE'}
            if cfg>=16:
                require(got=={'Q'},'extra control')
                continue
            order=tuple(f.word.rindex(x)<f.word.rindex(y) for x,y in PAIRS.values())
            require(order==tuple(bool(cfg&(1<<i)) for i in range(3)) and
                    f.grid=='BOTH' and f.record==(cfg<8),'toy rotation')
            pattern[d.year<2019,p,t,order,f.record]+=1
    require(len(pattern)==2176 and set(pattern.values())=={1},'balanced crossover')
    actual={'Q':2720,'AP':2176,'A':1088,'AR':1088,'BP':2176,'B':1088,'BR':1088,
            'CQ':2176,'CP':1088,'C':544,'CR':544}
    for k,n in actual.items():
        require(len(books[k]['trades'])==n and len(books['E_'+k]['trades'])==n+119,
                'unexpected controls '+k)


def replay(mode):
    require(mode in PINS and TEMP.resolve()==TEMP,'fixture only')
    root=TEMP/('candidate503_'+mode+'_01')
    data=checked_bytes(root/'wave.jsonl')
    require(digest(data)==PINS[mode] and root.resolve()==root,'fixture pin')
    source=smoke.freeze()
    events=list(map(parse_entry,data.splitlines()))
    require(len(events)==58 and events[-1]['status']=='SUCCESS' and events[0]['sources']==source,
            'input binding')
    result=smoke.review(root,mode,source)
    require(packed(result)==packed(events[-1]['result']) and result['maximum']==0,'pair drift')
    counts=result['execution']
    require(counts['buys']==(0 if mode=='cash' else 119) and
            all(len(x)==17 for x in result['roles'].values()),'REF check')
    results=[]
    ids=set()
    for i,role in enumerate(ROLES):
        entries=events[1+28*i:29+28*i]
        end=entries[-1]
        require(len(end['files'])==323 and sum(x.endswith('.parquet') for x in end['files'])==267
                and end['charged']<smoke.BUDGET and
                tuple(q['start']['name'] for q in entries[3:-1])==PLANNED,'fixture size')
        ids.update(q['start']['attempt_id'] for q in entries[3:-1])
        results.append(role_data(root/role,mode,role,entries))
    require(len(ids)==48 and results[0]==results[1],'coverage parity')
    counts={}
    for k,item in results[0].items():
        for metric,c in item.items():
            if metric=='flow':
                continue
            require((c['status']=='SUPPORTED')==(mode=='matrix'),'unexpected coverage '+k)
            if mode!='matrix':
                require(c['sign'] is None and c['weight']==0,'spurious estimate')
            counts[k+'_'+metric]=[c['weight'],*c['matched']]
    require(len(counts)==60,'incomplete coverage')
    return dict(name=mode,pin=PINS[mode],calls=48,files=646,tables=534,
                role_sha=digest(packed(results[0])),groups=counts),ids


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'number')
    log=HERE/'s503'/('replay'+num+'.jsonl')
    emit(log,'START',code=sha(Path(__file__)),pins=PINS)
    try:
        ids=set()
        for mode in PINS:
            evidence,subset=replay(mode)
            require(not ids&subset,'reused id')
            ids.update(subset)
            emit(log,'PAIR',proof=evidence)
            print(mode,flush=True)
        require(len(ids)==144,'total calls')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',original_calls=len(ids))
    print(sha(log))


if __name__=='__main__':
    run(sys.argv[1])
