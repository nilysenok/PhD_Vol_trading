"""Audit only a signed pair receipt, including its reference and completeness."""
import re
import sys
from audit_s505_pair import FIELDS, CONTROL
from audit_s506_run import (BASE, BOOKS, HERE, ROLES, TRIALS, decode, demand, digest, folder,
                            grant, lines, read, signature, walk)


def metrics(result):
    ref=result['ref']
    demand(0<=result['maximum']<=2e-12 and ref['max_abs_table_delta']==0
           and ref['tables']==20 and ref['rows']>0 and set(result['roles'])==set(ROLES),'reference')
    for role in ROLES:
        pins=result['roles'][role]
        demand(set(pins)==FIELDS and all(re.fullmatch('[a-f0-9]{64}',v) for v in pins.values()),'pins')
    books=result['books']
    demand(set(books)==set(BOOKS[1:]),'book names')
    for key,book in books.items():
        n,k=book['trades'],book['removed']
        limit=62084 if key.startswith('E_') and key!='E_REF' else 31042
        demand(type(n) is type(k) is int and 0<=n<=limit and
               k==min(n,max(1,round(n*.05))),'removals')
    night=books['E_REF']['trades']
    demand(result['execution']['buys']==night,'resized reference')
    # A missing opening can move the actual sale and displace another entry.
    # Reconciliation of individual overlaps belongs to the later authorized study.
    gap={k:books['E_'+k]['trades']-books[k]['trades']-night for k in BOOKS[2:14]}
    return dict(books=len(books),maximum=result['maximum'],execution=result['execution'],ref=ref,
                unequal_counts=sum(v!=0 for v in gap.values()))


def comparison(check,count,pair):
    act=decode(read(HERE/'S506_COUNT_01.json',count))
    runs={e['role']:e['receipt'] for e in act['publications']}
    grants={e['role']:e['grant'] for e in act['publications']}
    pins=[runs[r] for r in ROLES]
    current=walk(check,pins)
    demand(signature(dict(current,event='PASS'))==signature(act) and current['N']==20978,'count')
    raw=read(HERE/'S506_pair_01.json')
    spec=grant('pair',check,digest(read(HERE/'S506_RELEASE.md')),pins)
    demand(signature(decode(raw))==signature(spec),'pair grant')
    head,tail=lines(read(BASE/'S506_pair_01.jsonl',pair))
    demand(head['status']=='START' and tail['status']=='SUCCESS' and head['pair']==digest(raw)
           and head['proof']==check and head['grants']==[grants[r] for r in ROLES]
           and head['calls']==tail['calls']==0,'pair')
    result=tail['result']
    prior=lines(read(HERE/'S5/pair05_01.jsonl',CONTROL))[-1]['result']
    demand(result['roles']==prior['hashes'] and prior['ref']==dict(**result['ref'],**result['execution']),
           'S5CTRL drift')
    return metrics(result)


def artificial(mode):
    demand(mode in TRIALS,'only signed fixtures')
    root=folder(mode,'author').parent
    head,*_,tail=lines(read(root/'wave.jsonl',TRIALS[mode]))
    demand(head['mode']==mode and tail['status']=='SUCCESS' and head['calls_R']==0,'trial')
    return tail['result']


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['fixtures']:
        for label in TRIALS:
            print(label,metrics(artificial(label)))
    else:
        demand(len(args)==3 and all(re.fullmatch('[a-f0-9]{64}',v) for v in args),'CHECK COUNT PAIR')
        print(comparison(*args))
