"""Reconcile the approved S6/S5 comparisons with the preceding REF receipts.

Only signed pair summaries and counter records are needed. Never load a market
panel, an individual order, or a candidate portfolio to perform this check.
"""
import json
import re
import sys

from audit_c131 import HERE, read, lines, demand, unique
from audit_s5ctrl import BASE as S5_RUN, PAIR as CONTROL
from audit_s501_run import DAY
from audit_s601 import ARMS, digest
from audit_s601_run import ROLES

C131 = '6242a9d1bef286d9c920db24091efbea124fb467727c59712c4b01909d412c77'
PRIMARY = {'sharpe','years','drawdown','measure','without_best5'}
TARGET = {'sharpe_ew','dohodnost_pct','prosadka_pct','dolya_pribylnyh_dnej_pct'}


def object_data(raw):
    return json.loads(raw,object_pairs_hook=unique)


def counts(name):
    data = object_data(read(HERE/f'{name}01_COUNT_01.json'))
    demand(data['event']=='PASS' and data['N']==sum(data['current'].values()),'counter record')
    pubs = [p for p in data['publications'] if p['strategy']==name]
    demand([p['role'] for p in pubs]==list(ROLES),'role order')
    for p in pubs:
        demand(p['grant']==digest(read(HERE/f"{name}01_{p['role']}_01.json")),'grant')
    return pubs,dict(data['current'],N=data['N'])


def flags(values, keys):
    demand(set(values)==keys and all(type(v) is bool for v in values.values()),'gate schema')
    return sum(values.values())


def screen(record):
    report,decisions = record['report'],record['decision']
    demand(record['calls']==0 and (report['views'],report['tables'],report['positions'])==(12,234,204)
           and set(report['trades'])==set(ARMS[1:]) and 0<=report['max_abs']<=2e-12,'comparison')
    demand(set(decisions)==set('ABC'),'centers')
    result = {}
    for center,control in zip('ABC',('RA','UB','HC')):
        fields = decisions[center]
        contrasts = {f'S6-01:{center}~{peer}:{part}:{metric}' for peer in (control,'N','REF')
                     for part in ('R1','R2') for metric in ('X','K')}
        a = flags(fields['primary'],PRIMARY)
        b = flags(fields['target'],TARGET)
        c = flags(fields['money'],contrasts)
        stage = 'CONTINUE' if a==5 and c==12 else 'REJECT'
        if fields['insufficient']:
            stage = 'INSUFFICIENT'
        demand(fields['stage']==stage and fields['all_targets'] is (b==4)
               and fields['later']=='NOT_RUN','gate mismatch')
        result[center] = dict(primary=a,targets=b,positive=c,stage=stage,
                              missing=len(fields['insufficient']))
    return dict(rows=report['rows'],maximum=report['max_abs'],centers=result)


def s6(pin):
    pubs,before = counts('S6')
    grant = read(HERE/'S601_pair_01.json')
    rows = lines(read(HERE/'S6/pair_s601_01.jsonl',pin))
    demand([r['event'] for r in rows]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
                                        'COUNTS','MATCH','PASS'],'S6 incomplete')
    start = rows[0]
    spec = object_data(grant)
    demand(start['spec']==spec and start['go']==digest(grant) and start['calls']==spec['calls']==0
           and spec['runs']=={p['role']:p['receipt'] for p in pubs}
           and spec['before']==rows[5]['before']==before,'S6 scope')
    for entry,publication in zip(rows[1:3],pubs):
        demand(all(entry[k]==publication[k] for k in ('role','files','charged'))
               and entry['pin']==publication['receipt'],'S6 publication')
    previous = lines(read(HERE/'S6/preflight/pair02.jsonl',C131))[3:5]
    demand(rows[3:5]==previous and all(len(r['witness'])==17 for r in previous),'C131 REF drift')
    c = rows[5]
    expected = {key for arm in rows[-2]['decision'].values() for key in arm['money']}
    demand(c['denominator']=={'B7':128,'B4':16} and set(c['corrections'])=={'B7','B4'},'grids')
    for grid,values in c['corrections'].items():
        # With more trials than sign masks every nonzero tail saturates at 1.
        demand(before['N']>=c['denominator'][grid] and set(values)==expected
               and set(values.values())=={c['denominator'][grid]},'adjusted sign counts')
    return screen(rows[-2])


def s5_result(result):
    demand(0<=result['maximum']<=2e-12 and result['ref']['max_abs_table_delta']==0
           and result['ref']['tables']==20,'S5 tolerance')
    books = result['books']
    demand(set(books)==set(DAY)|{'E_'+x for x in DAY}|{'E_REF'},'S5 book set')
    for x in books.values():
        demand(type(x['trades']) is int and type(x['removed']) is int
               and 0<=x['removed']<=x['trades'],'S5 removals')
    demand(books['E_REF']['trades']==result['execution']['buys'],'resized REF')
    return dict(books=len(books),maximum=result['maximum'],reference=result['execution'])


def s5(pin):
    pubs,_ = counts('S5')
    start,end = lines(read(S5_RUN/'S501_pair_01.jsonl',pin))
    demand(start['status']=='START' and end['status']=='SUCCESS' and start['calls']==end['calls']==0
           and start['grants']==[p['grant'] for p in pubs] and
           all(start['proof']==p['proof'] for p in pubs),'S5 scope')
    result = end['result']
    prior = lines(read(HERE/'S5/pair05_01.jsonl',CONTROL))[-1]['result']
    demand(prior['hashes']==result['roles'] and all(len(p)==17 for p in prior['hashes'].values())
           and prior['ref']==dict(**result['ref'],**result['execution']),'S5CTRL REF drift')
    return s5_result(result)


if __name__=='__main__':
    name,pin = sys.argv[1:]
    demand(re.fullmatch('[0-9a-f]{64}',pin),'receipt SHA')
    print(json.dumps({'S5':s5,'S6':s6}[name](pin),sort_keys=True))
