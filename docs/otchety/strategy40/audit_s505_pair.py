"""Verify the comparison of the two S5-05 books from signed receipts only."""
import json
import re
import sys

from audit_s505_run import BASE, BOOKS, CHECK, HERE, PINS, ROLES, decode, demand, digest, lines, read, walk
from audit_s5ctrl import PAIR as CONTROL

FIELDS = set(('best5_ranking best5_reduced_days best5_selected crossings decisions dni evening '
              'events ledger orders positions rate trades c105_rate_adjusted_calendar '
              'c105_rate_adjusted_nominal c105_rate_base_calendar c105_rate_base_nominal').split())


def metrics(result):
    ref = result['ref']
    demand(0<=result['maximum']<=2e-12 and ref['max_abs_table_delta']==0
           and ref['tables']==20 and ref['rows']>0 and set(result['roles'])==set(ROLES),'REF')
    for role in ROLES:
        pins = result['roles'][role]
        demand(set(pins)==FIELDS and all(re.fullmatch('[a-f0-9]{64}',v) for v in pins.values()),'pins')
    books = result['books']
    demand(set(books)==set(BOOKS[1:]),'book names')
    for book in books.values():
        n,k = book['trades'],book['removed']
        demand(type(n) is type(k) is int and n>=0 and k==min(n,max(1,round(n*.05))),'removals')
    demand(result['execution']['buys']==books['E_REF']['trades'],'resized REF')
    for k in BOOKS[2:14]:
        demand(books['E_'+k]['trades']==books[k]['trades']+books['E_REF']['trades'],
               'combined purchases')
    # X and Y are disjoint, and the same first purchases are present in each book.
    for prefix in ('','E_'):
        counts={k:books[prefix+k]['trades'] for k in ('N','M','MA','MB','OA','OB','A','B','L','C','CP','CH')}
        repeats={k:n-counts['N'] for k,n in counts.items()}
        demand(all(n>=0 for n in repeats.values()) and
               repeats['M']==repeats['MA']+repeats['MB'] and
               repeats['L']==repeats['A']+repeats['B'],'state partition')
        demand(repeats['A']<=repeats['MA'] and repeats['B']<=repeats['MB'] and
               repeats['C']<=min(repeats['CP'],repeats['CH']) and
               repeats['CP']+repeats['CH']-repeats['C']<=repeats['L'] and
               repeats['OA']<=repeats['MA'] and repeats['OB']<=repeats['MB'] and
               repeats['CH']<=repeats['OA']+repeats['OB'],'conditional repeat')
    return dict(books=len(books),maximum=result['maximum'],execution=result['execution'],ref=ref)


def comparison(count,pair):
    act = decode(read(HERE/'S505_COUNT_01.json',count))
    runs = {e['role']:e['receipt'] for e in act['publications']}
    grants = {e['role']:e['grant'] for e in act['publications']}
    check = walk([runs[r] for r in ROLES])
    demand(dict(check,event='PASS')==act and check['N']==20888,'count')
    raw = read(HERE/'S505_pair_01.json')
    spec = dict(decision='GO',role='pair',round='S505',attempt='01',calls=0,counters=[9691,11197],
                proof_sha256=CHECK,queue_sha256=digest(read(HERE/'S505_RELEASE.md')),
                cutoff='2021-12-30',out='data/run/strategy40/S5/S505_pair_01.jsonl',runs=runs)
    demand(json.dumps(decode(raw),sort_keys=True)==json.dumps(spec,sort_keys=True),'pair grant')
    head,tail = lines(read(BASE/'S505_pair_01.jsonl',pair))
    demand(head['status']=='START' and tail['status']=='SUCCESS' and head['pair']==digest(raw)
           and head['proof']==CHECK and head['grants']==[grants[r] for r in ROLES]
           and head['calls']==tail['calls']==0,'pair')
    result = tail['result']
    prior = lines(read(HERE/'S5/pair05_01.jsonl',CONTROL))[-1]['result']
    demand(result['roles']==prior['hashes'] and prior['ref']==dict(**result['ref'],**result['execution']),
           'S5CTRL drift')
    return metrics(result)


def artificial(mode):
    head,*_,tail = lines(read(BASE/f'candidate505_{mode}_01/wave.jsonl',PINS[mode]))
    demand(head['mode']==mode and tail['status']=='SUCCESS','artificial receipt')
    return tail['result']


if __name__=='__main__':
    args = sys.argv[1:]
    if args==['fixtures']:
        for label in PINS:
            print(label,metrics(artificial(label)))
    else:
        demand(len(args)==2 and all(re.fullmatch('[a-f0-9]{64}',v) for v in args),'COUNT PAIR')
        print(comparison(*args))
