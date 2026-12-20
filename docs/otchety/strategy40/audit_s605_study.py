"""Cross-check S6-05 signed analysis receipts without decoding any history or trades."""
import json
from pathlib import Path
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import object_data
from audit_s602_pair import inventory
from audit_s605_pair import FIFTH, PAIR, ROLES, digest

STUDY=HERE/'S6/study05'
SYNTH='d2c6d8f4caf1fac252e5e6b794d00859e4515f7601f33df3d6d4c21beccaf245'
ARMS=[k.split(':')[1] for k in FIFTH[1:]]
SIZES=dict(P=153*27,S=18*3,C=18*8,V=420,sensitivity=301,scores=22,composition=280,
           drawdown=18*17,loss_counts=18*18,loss_pairs=18*17,masks=76*(128+16),matched=14,
           omissions=1824,orientation=448,pairs=28*2,support=948,ticker_year=18*17*7)


def dimensions(items):
    if set(items)!=set('CDFGHJLPRSTUVW'):
        return False
    rows={k:v['rows'] for k,v in items.items()}
    return (all(type(v) is int and v>=0 for v in rows.values())
            and all(rows[k]==SIZES[k] for k in 'CPSV') and rows['W']==301
            and rows['G']==rows['U']==rows['T'] and rows['J']==18*17
            and all(rows[k]>0 and rows[k]%(18*17)==0 for k in 'DF') and rows['F']<=rows['D'])


def fixtures():
    entries=lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(entries[-1]['event']=='PASS' and len(entries[0]['code'])==60,'synthetic receipt')
    totals=[]
    for e in entries:
        if e['event']!='MATCH':
            continue
        data=e['summary']
        demand(len(data)==30 and all(data[k]['rows']==n for k,n in SIZES.items()),'synthetic totals')
        demand(dimensions(e['details']) and all(e['details'][k]['max_abs']==0 for k in 'FGW'),
               'synthetic study')
        totals.append(sum(r['rows'] for r in data.values()))
    demand(len(totals)==3,'trial count')
    return totals


def projection(inventory):
    expected = set('review/family.json review/panels.parquet review/rights.parquet review/ranks.parquet '
                   'review/holds.parquet review/support.parquet selected/result.json'.split())
    for arm in ARMS:
        prefix = 'selected/id_'+('S6-05:'+arm).encode().hex()+'_'
        names = 'positions dni source_calendar rate ledger trades best5_selected decisions orders events'.split()
        if arm=='ALL':
            names.append('prefix')
        for name in names:
            pattern = prefix+'[a-f0-9]{32}/primary/'+name+r'\.parquet'
            key, = [k for k in inventory if re.fullmatch(pattern,k)]
            expected.add(key)
    demand(len(expected)==188,'analysis input count')
    return {k:inventory[k] for k in expected}


def plan(pair_pin,plan_pin):
    rows = lines(read(PAIR,pair_pin))
    data = object_data(read(STUDY/'plan01.json',plan_pin))
    trial = lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(rows[-1]['event']==trial[-1]['event']=='PASS' and data['fixtures']==SYNTH
           and data['pair']==pair_pin and data['calls']==0 and data['receipts']==rows[0]['spec']['runs']
           and data['method']=='S6-05:v1:R:MARKET_A_COUNTER_B2' and data['limit']==256*1024**2
           and len(data['code'])==60 and data['code']==trial[0]['code'] and set(data['files'])==set(ROLES),'plan')
    for name,key in data['code'].items():
        read(Path(name),key)
    for role in ROLES:
        pub = lines(read(BASE/f'S605_{role}_01/run.jsonl',data['receipts'][role]))[-2]
        demand(pub['event']=='PUBLISHED' and pub['charged']+data['limit']<=3*2**30,'budget')
        files = data['files'][role]
        demand(files==projection(pub['inventory']),'plan coverage')
    return dict(roles=len(ROLES),files=188,code=len(data['code']),calls=0)


def study(role,plan_pin,journal_pin):
    demand(role in ROLES,'role')
    name = f'S605_analysis_{role}_01'
    root = BASE/name
    grant = read(HERE/(name+'.json'))
    expected = dict(decision='GO',method='S6-05:v1:R:MARKET_A_COUNTER_B2',calls=0,
                    plan_sha256=plan_pin,role=role,out='data/run/strategy40/S6/'+name)
    demand(object_data(grant)==expected and read(STUDY/'plan01.json',plan_pin),'analysis scope')
    events = lines(read(root/'journal.jsonl',journal_pin))
    demand([e['event'] for e in events]==['START']+['BEGIN','DONE']*18+['SUCCESS']
           and events[0]['approval']==digest(grant) and events[0]['plan']==plan_pin
           and events[0]['calls']==events[-1]['calls']==0 and events[0]['role']==role,'analysis binding')
    demand([e['name'] for e in events[1:-1:2]]==[e['name'] for e in events[2:-1:2]]==ARMS,'path scope')
    items = events[-1]['files']
    demand(dimensions(items),'analysis tables')
    plan_data=object_data(read(STUDY/'plan01.json',plan_pin))
    report=lines(read(PAIR,plan_data['pair']))[-2]['report']
    demand(items['F']['rows']==len(ARMS)*report['opportunities'] and
           items['G']['rows']==sum(report['trades'].values()),'rights and trades')
    return inventory(root,items,'parquet',231*1024**2)


def matching(plan_pin,author,independent,pair_pin):
    start,stop = lines(read(STUDY/'pair01.jsonl',pair_pin))
    demand(start['event']=='START' and stop['event']=='PASS' and start['plan']==plan_pin
           and start['calls']==stop['calls']==0 and set(start['receipts'])==set(ROLES),'analysis pair')
    report = stop['details']
    demand(dimensions(report) and all(report[k]['max_abs']==0 for k in 'FGW'),'exact study agreement')
    for role,pin in zip(ROLES,(author,independent)):
        study(role,plan_pin,pin)
        path = BASE/f'S605_analysis_{role}_01/journal.jsonl'
        output = lines(read(path,pin))[-1]['files']
        demand(start['receipts'][role]==[pin,{k+'.parquet':v['sha'] for k,v in output.items()}],'pair inputs')
        demand(set(report)==set(output) and all(0<=report[k]['max_abs']<=2e-12
               and report[k]['rows']==r['rows'] for k,r in output.items()),'study deltas')
    return dict(rows=sum(x['rows'] for x in report.values()),maximum=max(x['max_abs'] for x in report.values()))


def aggregates(plan_pin,pair_pin,summary_pin):
    begin,end = lines(read(STUDY/'summary01.jsonl',summary_pin))
    demand(begin['event']=='START' and end['event']=='SUCCESS' and begin['calls']==end['calls']==0
           and begin['plan']==plan_pin and begin['pair']==pair_pin and begin['limit']==24*1024**2,
           'aggregate scope')
    demand(lines(read(STUDY/'pair01.jsonl',pair_pin))[-1]['event']=='PASS','analysis verification')
    keys = set(lines(read(STUDY/'synthetic01.jsonl',SYNTH))[-2]['summary'])
    items = end['files']
    demand(set(items)==keys and len(keys)==30 and all(items[k]['rows']==n for k,n in SIZES.items()),'aggregate tables')
    return inventory(BASE/'S605_report_01',items,'csv',24*1024**2-262144)


if __name__=='__main__':
    fn = {'fixtures':fixtures,'plan':plan,'study':study,
          'matching':matching,'aggregates':aggregates}[sys.argv[1]]
    print(json.dumps(fn(*sys.argv[2:]),sort_keys=True,indent=2))
