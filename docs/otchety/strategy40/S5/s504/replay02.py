"""Read-only replay of three pinned artificial pairs, without trading callbacks."""
from collections import Counter
import math
import pandas as pd
from pathlib import Path
import re
import sys

from control05_scores import emit
from r05_adapter import HERE,require
from r05_replay import TEMP,ROLES,sha
from s504 import smoke
from s504.coverage import MONEY
from s504.replay import PINS,check_matrix
from s504.diagnose import FAIL
from s504.settle import postings,evaluate
from s504.pack import shared,unpack
from s504.prefix import compare
from s504.engine import recover
from s504.reader import inspect
from s504.schema import DAY,NAMES
from s504.storage import checked_bytes,digest,parse_entry,packed,PLANNED
from c104_artifacts import verify_table

DIAG='08ea5b3809206e0a076bfa18ca291aed7451087062581efe9bec94bc627c99ef'
HOME=HERE/'s504'


def bindings():
    require(sha(HOME/'replay01.jsonl')==FAIL and sha(HOME/'diagnose01.jsonl')==DIAG,'prefix')
    return {k:sha(HOME/k) for k in ('REPLAY02.md','prefix.py','diagnose.py','settle.py','replay.py',
            'test_overlap_s504.py','test_prefix_s504.py','test_settle_s504.py','replay02.py')}


def role_data(folder,mode,role,entries):
    proof=entries[1]['proof']
    views,source=inspect(folder,mode,role,proof,entries[3:-1])
    require(source['run_id']==entries[2]['run_id'],'source identity')
    def table(name,k):
        return verify_table(folder/'selected',views[name]['artifacts'][k])
    signals=recover(table('E_REF','context'),{k:table(k,'opportunity') for k in DAY})
    require(len(signals)==31042,'incomplete context')
    books={k:{field:table(k,field) for field in ('trades','requests','dni')} for k in NAMES[1:]}
    if mode=='matrix':
        check_matrix(signals,books)
    axis=shared(table('REF118','positions'))
    traces={}
    for name in NAMES[1:]:
        data=unpack(axis,table(name,'vector'),views[name]['projection'],role,name)
        traces[name]=postings(data,books[name]['trades'])
    unions={}
    # On a complete decision window the preceding position must already be sold.
    # An evening signal also proves a 17:40 opening. Check actual keys, not just totals.
    def actions(df):
        keys=['ticker','known']
        require(not df.duplicated(keys).any(),'duplicate slots')
        return df.sort_values(keys).reset_index(drop=True)
    for k in DAY:
        both=books['E_'+k]['requests']
        for route,flag in ((k,False),('E_REF',True)):
            pure=books[route]['requests']
            same=both[both.night==flag]
            pd.testing.assert_frame_equal(actions(pure),actions(same),check_exact=True,check_dtype=False)
        daytime=traces[k].proof
        evening=traces['E_REF'].proof
        require(not daytime.keys()&evening.keys(),'overlap')
        unions[k]=compare({**daytime,**evening},traces['E_'+k].proof,True)
    overlap={}
    comparisons={}
    for left,right in MONEY:
        def key(trade):
            return trade.ticker,trade.vhod
        def amounts(name):
            df=books[name]['trades']
            out={key(t):float(t.rezultat) for t in df.itertuples()}
            require(len(out)==len(df),'trade keys')
            return out
        a,b=amounts(left),amounts(right)
        overlap[left+"-"+right]=compare(traces[left].proof,traces[right].proof)
        common=a.keys()&b.keys()
        gained=a.keys()-common
        lost=b.keys()-common
        delta=math.fsum(a[k] for k in gained)-math.fsum(b[k] for k in lost)
        delta+=math.fsum(a[k]-b[k] for k in common)
        total=math.fsum(books[left]['dni'].net)-math.fsum(books[right]['dni'].net)
        require(abs(total-delta)<2e-12,'money mismatch')
        comparisons[left+'-'+right]=[len(common),len(gained),len(lost)]
    require(len(comparisons)==31,'cash pair inventory')
    if mode=='matrix':
        expected=parse_entry(checked_bytes(HOME/'diagnose01.jsonl').splitlines()[-1])
        require(dict(unions=unions,pairs=overlap)==expected['evidence'],'diagnostic drift')
    return evaluate(signals,books,traces),comparisons


def replay(mode):
    require(mode in PINS and TEMP.resolve()==TEMP,'fixture only')
    root=TEMP/('candidate504_'+mode+'_01')
    data=checked_bytes(root/'wave.jsonl')
    require(digest(data)==PINS[mode] and root.resolve()==root,'fixture pin')
    source=smoke.freeze()
    events=list(map(parse_entry,data.splitlines()))
    require(len(events)==62 and events[-1]['status']=='SUCCESS' and events[0]['sources']==source,
            'input binding')
    result=smoke.review(root,mode,source)
    require(packed(result)==packed(events[-1]['result']) and result['maximum']==0,'pair drift')
    counts=result['execution']
    require(counts['buys']==(0 if mode=='cash' else 119) and
            all(len(x)==17 for x in result['roles'].values()),'REF check')
    results=[]
    ids=set()
    for i,role in enumerate(ROLES):
        entries=events[1+30*i:31+30*i]
        end=entries[-1]
        require(len(end['files'])==348 and sum(x.endswith('.parquet') for x in end['files'])==288
                and end['charged']<smoke.BUDGET and
                tuple(q['start']['name'] for q in entries[3:-1])==PLANNED,'fixture size')
        ids.update(q['start']['attempt_id'] for q in entries[3:-1])
        results.append(role_data(root/role,mode,role,entries))
    require(len(ids)==52 and results[0]==results[1],'coverage parity')
    counts={}
    conditional,money=results[0]
    for k,c in conditional.items():
        require((c['status']=='SUPPORTED')==(mode=='matrix'),'unexpected coverage '+k)
        if mode!='matrix':
            require(c['sign'] is None and c['weight']==0,'spurious estimate')
        counts[k]=[c['weight'],*c['matched']]
    require(len(counts)==100,'incomplete coverage')
    precision={k:{field:c[field] for field in ('ratio','exact','fresh','prefix','within','sign',
                  'exact_sign','fresh_sign','agreement')} for k,c in conditional.items()}
    if mode=='matrix':
        signs=Counter((q['sign'],q['exact_sign']) for q in precision.values())
        require(signs=={(0,0):42,(1,0):19,(-1,0):19,(-1,-1):12,(1,1):8},'independent audit')
    else:
        require(all(v is None for q in precision.values() for v in q.values()),'no effect')
    return dict(name=mode,precision=precision,pin=PINS[mode],calls=52,files=696,tables=576,
                role_sha=digest(packed(results[0])),groups=counts,money=money),ids


def run(num):
    require(num=='02','number')
    log=HERE/'s504'/('replay'+num+'.jsonl')
    code=bindings()
    emit(log,'START',code=sha(Path(__file__)),methods=code,pins=PINS,failure=FAIL,diagnostic=DIAG)
    try:
        ids=set()
        for mode in PINS:
            evidence,subset=replay(mode)
            require(not ids&subset,'reused id')
            ids.update(subset)
            emit(log,'PAIR',proof=evidence)
            print(mode,flush=True)
        require(len(ids)==156 and code==bindings(),'total calls or sources')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',original_calls=len(ids))
    print(sha(log))


if __name__=='__main__':
    run(sys.argv[1])
