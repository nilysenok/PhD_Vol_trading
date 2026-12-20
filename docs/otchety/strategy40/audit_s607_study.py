"""Cross-check S6-07 signed analysis receipts without decoding any history or trades."""
import json
from pathlib import Path
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import object_data
from audit_s602_pair import inventory
from audit_s607_pair import PAIR, ROLES, digest
from audit_s607 import KEYS

STUDY=HERE/'S6/study07'
SYNTH='12357c9c97995a482e22b60dbbb5cb73d84e3cb85b0709b1d87e6a3ccf7a6d9b'
ARMS=KEYS[1:]
SIZES=dict(P=25*27*12,O=300*3,S=25*3,C=25*8,V=41*3*5,sensitivity=2*516,scores=29,composition=41*10,
           loss_counts=25*18,loss_pairs=25*17,masks=100*(128+16),matched=24,
           omissions=24*100,means=144,pairs=41*2,support=242,ticker_year=25*17*7,tests=202,
           amounts=300,evening=36,reservation=25*3, lists=41*3,effects=41*3*13,ranked=25*3,
           scaled=41*3,joint=300*3,trimmed=25*9,distribution=144*6,entry_bridge=36,
           substitution=36*7,threshold=36*2,price=864,funnel=548,events=4464)
VARIABLE=set('drawdown hours trades quantiles days ticker_quarter clock state time execution '
             'boundaries strata highs sales calendar morning replacement'.split())


def complete(data):
    return (set(data)==set(SIZES)|VARIABLE and len(data)==51
            and all(type(x['rows']) is int and x['rows']>=0 for x in data.values())
            and all(data[k]['rows']==n for k,n in SIZES.items()))


def dimensions(items):
    if set(items)!=set('CDFGHIJLOPRSTUVW'):
        return False
    rows={k:v['rows'] for k,v in items.items()}
    return (all(type(v) is int and v>=0 for v in rows.values())
            and all(rows[k]==SIZES[k] for k in 'CPSVO') and rows['W']==1032
            and rows['G']==rows['U']==rows['T'] and rows['J']==25*17
            and rows['I']==31042 and rows['F']==37*rows['I']
            and rows['D']==25*rows['R']>0 and rows['R']%17==0)


def fixtures():
    entries=lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(entries[-1]['event']=='PASS' and len(entries[0]['code'])==77,'synthetic receipt')
    totals=[]
    for e in entries:
        if e['event']!='MATCH':
            continue
        data=e['summary']
        demand(complete(data),'synthetic totals')
        demand(dimensions(e['details']) and all(e['details'][k]['max_abs']==0 for k in 'FGWI'),
               'synthetic study')
        totals.append(sum(r['rows'] for r in data.values()))
    demand(totals==[48914,54220,66366],'trial count')
    return totals


def projection(inventory):
    expected = set('review/family.json review/panels.parquet review/rights.parquet review/ranks.parquet '
                   'review/holds.parquet review/support.parquet review/charges.parquet selected/result.json'.split())
    for arm in ARMS:
        prefix = 'selected/id_'+('S6-07:'+arm).encode().hex()+'_'
        names = 'positions dni source_calendar rate ledger trades best5_selected decisions orders events'.split()
        if arm!='REF':
            names.append('campaigns')
        if arm=='Q':
            names.append('prefix')
        for name in names:
            pattern = prefix+'[a-f0-9]{32}/primary/'+name+r'\.parquet'
            key, = [k for k in inventory if re.fullmatch(pattern,k)]
            expected.add(key)
    demand(len(expected)==283,'analysis input count')
    return {k:inventory[k] for k in expected}


def plan(pair_pin,plan_pin):
    rows = lines(read(PAIR,pair_pin))
    data = object_data(read(STUDY/'plan01.json',plan_pin))
    trial = lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(rows[-1]['event']==trial[-1]['event']=='PASS' and data['fixtures']==SYNTH
           and data['pair']==pair_pin and data['calls']==0 and data['receipts']==rows[0]['spec']['runs']
           and data['method']=='S6-07:v1:R:MARKET_A_COUNTER_B2' and data['limit']==256*1024**2
           and len(data['code'])==77 and data['code']==trial[0]['code'] and set(data['files'])==set(ROLES),'plan')
    demand(fixtures()==[48914,54220,66366], 'trial provenance')
    for name,key in data['code'].items():
        read(Path(name),key)
    for role in ROLES:
        pub = lines(read(BASE/f'S607_{role}_01/run.jsonl',data['receipts'][role]))[-2]
        demand(pub['event']=='PUBLISHED' and pub['charged']+data['limit']<=3*2**30,'budget')
        files = data['files'][role]
        demand(files==projection(pub['inventory']),'plan coverage')
    return dict(roles=len(ROLES),files=283,code=len(data['code']),calls=0)


def study(role,plan_pin,journal_pin):
    demand(role in ROLES,'role')
    name = f'S607_analysis_{role}_01'
    root = BASE/name
    grant = read(HERE/(name+'.json'))
    expected = dict(decision='GO',method='S6-07:v1:R:MARKET_A_COUNTER_B2',calls=0,
                    plan_sha256=plan_pin,role=role,out='data/run/strategy40/S6/'+name)
    demand(object_data(grant)==expected and read(STUDY/'plan01.json',plan_pin),'analysis scope')
    events = lines(read(root/'journal.jsonl',journal_pin))
    demand([e['event'] for e in events]==['START','BOUND']+['BEGIN','DONE']*25+['SUCCESS']
           and events[0]['approval']==digest(grant) and events[0]['plan']==plan_pin
           and events[0]['calls']==events[-1]['calls']==0 and events[0]['role']==role,'analysis binding')
    demand([e['name'] for e in events[2:-1:2]]==[e['name'] for e in events[3:-1:2]]==ARMS,'path scope')
    demand(events[1]==dict(event='BOUND',role=role,count=283,calls=0),'analysis binding count')
    items = events[-1]['files']
    demand(dimensions(items),'analysis tables')
    plan_data=object_data(read(STUDY/'plan01.json',plan_pin))
    report=lines(read(PAIR,plan_data['pair']))[-2]['report']
    demand(items['I']['rows']==report['opportunities'] and
           items['G']['rows']==sum(report['trades'].values())==22706,'rights and trades')
    return inventory(root,items,'parquet',231*1024**2)


def matching(plan_pin,author,independent,pair_pin):
    start,stop = lines(read(STUDY/'pair01.jsonl',pair_pin))
    demand(start['event']=='START' and stop['event']=='PASS' and start['plan']==plan_pin
           and start['calls']==stop['calls']==0 and set(start['receipts'])==set(ROLES),'analysis pair')
    report = stop['details']
    demand(dimensions(report) and all(report[k]['max_abs']==0 for k in 'FGWI'),'exact study agreement')
    for role,pin in zip(ROLES,(author,independent)):
        study(role,plan_pin,pin)
        path = BASE/f'S607_analysis_{role}_01/journal.jsonl'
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
    demand(set(items)==keys and complete(items),'aggregate tables')
    return inventory(BASE/'S607_report_01',items,'csv',24*1024**2-262144)


if __name__=='__main__':
    fn = {'fixtures':fixtures,'plan':plan,'study':study,
          'matching':matching,'aggregates':aggregates}[sys.argv[1]]
    print(json.dumps(fn(*sys.argv[2:]),sort_keys=True,indent=2))
