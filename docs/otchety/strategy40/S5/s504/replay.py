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
from s504.coverage import evaluate, MONEY
from s504.engine import recover
from s504.reader import inspect
from s504.schema import DAY,NAMES
from s504.storage import checked_bytes,digest,parse_entry,packed,PLANNED
from c104_artifacts import verify_table

PINS={'cash':'796900bcf4c03674ebf32282b629db893ed3ee409140d39a63ea770bd416c197', 'positive':'3fa647ac187904553d32e2f65531881a73ec774ae306f11372cc378c2034dae1', 'matrix':'7e0474e76619072476e2001c7a5823e7146b5be651ed55c999f6ecf35792e382'}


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
        def keyed(trades):
            return {(t.ticker,t.vhod):(t.vyhod if pd.notna(t.vyhod) else None,
                    t.cena_vhoda,float(t.rezultat).hex()) for t in trades.itertuples()}
        daytime=keyed(books[k]['trades'])
        evening=keyed(books['E_REF']['trades'])
        require(not daytime.keys()&evening.keys() and
                {**daytime,**evening}==keyed(books['E_'+k]['trades']),'combined route')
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
        common=a.keys()&b.keys()
        gained=a.keys()-common
        lost=b.keys()-common
        delta=math.fsum(a[k] for k in gained)-math.fsum(b[k] for k in lost)
        delta+=math.fsum(a[k]-b[k] for k in common)
        total=math.fsum(books[left]['dni'].net)-math.fsum(books[right]['dni'].net)
        require(abs(total-delta)<2e-12,'money mismatch')
        comparisons[left+'-'+right]=[len(common),len(gained),len(lost)]
    require(len(comparisons)==31,'cash pair inventory')
    return evaluate(signals,books),comparisons


def check_matrix(signals,books):
    from s504.artificial import cases
    from r05_adapter import PAPERS
    # The 18 indices are ordered x, then y, then z. Slots alternate in blocks of 21.
    pattern=Counter()
    for d,t,n in cases():
        for i,p in enumerate(PAPERS):
            item=signals[d,p]
            f=item.facts
            if i>=5:
                require(f.t==0,'unexpected peer Q')
                continue
            require(f.t==t and f.depth==1 and item.windows.count('Q')==1 and f.n==16 and
                    f.continuous==f.mask and f.efficiency==2 and f.grid=='OPEN','first window')
            got={k for k,v in item.decisions.items() if v.status=='ELIGIBLE'}
            expected={'Q'}
            if n<18:
                x,y,z=n//6,(n//2)%3,n%2
                expected.update(('T','AT','BA','CH'))
                expected.update([('BI',),('BI','BN','B'),('BN',)][x])
                expected.update([('CX',),('CX','CL','C'),('CL',)][y])
                if z:
                    expected.add('A')
                require(f.band==2 and f.a==240000/(14*1108) and f.er==1/9,'amplitude')
            else:
                require(f.band==0,'low ATR')
            require(expected==got,'rights matrix')
            pattern[d.year<2019,p,t,n]+=1
    require(len(pattern)==420 and set(pattern.values())=={5},'balanced crossover')
    actual={'Q':2100,'T':1800,'AT':1800,'A':900,'BA':1800,'BI':1200,'BN':1200,
            'B':600,'CH':1800,'CX':1200,'CL':1200,'C':600}
    for k,n in actual.items():
        require(len(books[k]['trades'])==n and len(books['E_'+k]['trades'])==n+119,
                'unexpected controls '+k)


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
    return dict(name=mode,pin=PINS[mode],calls=52,files=696,tables=576,
                role_sha=digest(packed(results[0])),groups=counts,money=money),ids


def run(num):
    require(re.fullmatch('[0-9]{2}',num),'number')
    log=HERE/'s504'/('replay'+num+'.jsonl')
    emit(log,'START',code=sha(Path(__file__)),pins=PINS)
    try:
        ids=set()
        for mode in PINS:
            evidence,subset=replay(mode)
            require(not ids&subset,'reused id')
            ids.update(subset)
            emit(log,'PAIR',proof=evidence)
            print(mode,flush=True)
        require(len(ids)==156,'total calls')
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',original_calls=len(ids))
    print(sha(log))


if __name__=='__main__':
    run(sys.argv[1])
