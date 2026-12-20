"""Verify the S6-02 pair and study without reading market data or trade values."""
import json
import re
import sys
from pathlib import Path

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import C131, PRIMARY, TARGET, flags, object_data
from audit_s602_run import CHECK, PRIOR, PROOF, ROLES, digest

PAIR = HERE/'S6/balance/pair_s602_01.jsonl'
STUDY = HERE/'S6/study02'
SYNTH = '3b456b461b75ae7e170e8821a16b69602ee3cbe20f549c2ec2e291d21263b8c6'
ARMS = 'REF ALL N MA A TT BT TZ BZ RC C'.split()
CENTERS = dict(A='MA',BT='TT',BZ='TZ',C='RC')
PARTS = ('R1','R2')


def screen(record):
    report,decisions = record['report'],record['decision']
    demand(record['calls']==0 and (report['views'],report['tables'],report['positions'])==(15,260,255)
           and set(report['trades'])==set(ARMS) and 0<=report['max_abs']<=2e-12,'comparison')
    demand(set(decisions)==set(CENTERS),'centers')
    out = {}
    for arm,own in CENTERS.items():
        f = decisions[arm]
        peers = ('ALL','N','REF',own)
        keys = {f'S6-02:{arm}~{p}:{h}:{k}' for p in peers for h in PARTS for k in ('X','K')}
        primary = flags(f['primary'],PRIMARY)
        targets = flags(f['target'],TARGET)
        positive = flags(f['money'],keys)
        required = set()
        for peer in peers:
            groups = ('left','right','bought_left','bought_right') if peer in ('REF','TT','TZ') else (
                'both','right','bought_inside','bought_right')
            required.update(f'{peer}/{h}/{g}' for g in groups for h in PARTS)
        missing = f['insufficient']
        demand(len(missing)==len(set(missing)) and set(missing)<=required,'support')
        stage = 'CONTINUE' if primary==5 and positive==16 else 'REJECT'
        if missing:
            stage = 'INSUFFICIENT'
        demand(f['stage']==stage and f['all_targets'] is (targets==4) and f['later']=='NOT_RUN','gate')
        out[arm] = dict(primary=primary,targets=targets,positive=positive,missing=len(missing),stage=stage)
    joint = all(out[k]['stage']=='CONTINUE' for k in ('BT','BZ'))
    demand(all(decisions[k]['joint_B'] is joint for k in ('BT','BZ')),'joint B')
    return dict(rows=report['rows'],maximum=report['max_abs'],centers=out)


def fixtures():
    proof = lines(read(PROOF,CHECK))
    out = {}
    for item in proof[-3:-1]:
        mode = item['kind']
        events = lines(read(BASE/f'S602_test_{mode}_01.jsonl',item['sha']))
        demand(events[0]['history']==0 and events[-1]['event']=='PASS','trial')
        out[mode] = screen(events[-2])
    return out


def count(pin):
    c = object_data(read(HERE/'S602_COUNT_01.json',pin))
    demand(c['event']=='PASS' and c['previous']==PRIOR and c['N']==20632 and
           c['current']==dict(S5=9499,S6=11133),'counters')
    pubs = c['publications']
    demand([p['role'] for p in pubs]==list(ROLES) and len({i for p in pubs for i in p['ids']})==24,'IDs')
    for p in pubs:
        demand(p['files']==307 and p['proof']==CHECK and len(p['ids'])==12 and p['strategy']=='S6'
               and p['grant']==digest(read(HERE/f"S602_{p['role']}_01.json")),'publication')
    return pubs


def pair(counter,pin):
    pubs = count(counter)
    grant = read(HERE/'S602_pair_01.json')
    rows = lines(read(PAIR,pin))
    demand([r['event'] for r in rows]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
                                        'COUNTS','MATCH','PASS'],'incomplete')
    runs = {p['role']:p['receipt'] for p in pubs}
    spec = dict(role='pair',attempt='01',round='S6-02:v1',calls=0,decision='GO',runs=runs,
                cutoff='2021-12-30',proof_sha256=CHECK,release_sha256=digest(read(HERE/'S602_RELEASE.md')),
                out=PAIR.relative_to(HERE.parents[2]).as_posix(),before=dict(S5=9499,S6=11133,N=20632))
    demand(object_data(grant)==spec==rows[0]['spec'] and rows[0]['go']==digest(grant) and
           rows[0]['calls']==0 and rows[5]['before']==spec['before'],'grant binding')
    for entry,p in zip(rows[1:3],pubs):
        demand(all(entry[k]==p[k] for k in ('role','files','charged')) and
               entry['pin']==p['receipt'],'role binding')
    previous = lines(read(HERE/'S6/preflight/pair02.jsonl',C131))[3:5]
    demand(rows[3:5]==previous and all(len(r['witness'])==17 for r in previous),'reference')
    expected = {key for f in rows[-2]['decision'].values() for key in f['money']}
    c = rows[5]
    demand(c['denominator']==dict(B7=128,B4=16) and set(c['corrections'])=={'B7','B4'},'grids')
    for grid,values in c['corrections'].items():
        demand(len(values)==64 and set(values)==expected and
               set(values.values())=={c['denominator'][grid]},'adjusted sign counts')
    return screen(rows[-2])


def plan(pair_pin,plan_pin):
    rows = lines(read(PAIR,pair_pin))
    data = object_data(read(STUDY/'plan01.json',plan_pin))
    trial = lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(rows[-1]['event']==trial[-1]['event']=='PASS' and data['fixtures']==SYNTH
           and data['pair']==pair_pin and data['calls']==0 and data['receipts']==rows[0]['spec']['runs']
           and data['method']=='S6-02:v1:R:MARKET_A_COUNTER_B2' and data['limit']==192*1024**2
           and data['code']==trial[0]['code'] and set(data['files'])==set(ROLES),'plan')
    for name,key in data['code'].items():
        read(Path(name),key)
    for role in ROLES:
        pub = lines(read(BASE/f'S602_{role}_01/run.jsonl',data['receipts'][role]))[-2]
        demand(pub['event']=='PUBLISHED' and pub['charged']+data['limit']<=2**31,'budget')
        files = data['files'][role]
        expected = set('review/family.json review/panels.parquet review/rights.parquet review/ranks.parquet '
                       'review/support.parquet selected/result.json'.split())
        for arm in ARMS:
            prefix = 'selected/id_'+('S6-02:'+arm).encode().hex()+'_'
            names = 'positions dni source_calendar rate ledger trades best5_selected decisions orders events'.split()
            if arm=='ALL':
                names.append('prefix')
            for name in names:
                pattern = prefix+'[a-f0-9]{32}/primary/'+name+r'\.parquet'
                key, = [k for k in pub['inventory'] if re.fullmatch(pattern,k)]
                expected.add(key)
        demand(len(expected)==117 and files=={k:pub['inventory'][k] for k in expected},'plan coverage')
    return dict(roles=len(ROLES),files=117,code=len(data['code']),calls=0)


def inventory(root,items,ext,limit):
    keys = {k+'.'+ext for k in items}
    if ext=='parquet':
        keys.add('journal.jsonl')
    demand({p.name for p in root.iterdir()}==keys,'unexpected file')
    size = 0
    for k,item in items.items():
        demand(type(item['rows']) is int and item['rows']>=0 and re.fullmatch('[a-f0-9]{64}',item['sha']),
               'table record')
        size += len(read(root/(k+'.'+ext),item['sha']))+4096
    demand(size<limit,'oversized')
    return dict(rows=sum(r['rows'] for r in items.values()),files=len(items),bytes_with_overhead=size)


def study(role,plan_pin,journal_pin):
    demand(role in ROLES,'role')
    name = f'S602_analysis_{role}_01'
    root = BASE/name
    grant = read(HERE/(name+'.json'))
    expected = dict(decision='GO',method='S6-02:v1:R:MARKET_A_COUNTER_B2',calls=0,
                    plan_sha256=plan_pin,role=role,out='data/run/strategy40/S6/'+name)
    demand(object_data(grant)==expected and read(STUDY/'plan01.json',plan_pin),'analysis scope')
    events = lines(read(root/'journal.jsonl',journal_pin))
    demand([e['event'] for e in events]==['START']+['BEGIN','DONE']*11+['SUCCESS']
           and events[0]['approval']==digest(grant) and events[0]['plan']==plan_pin
           and events[0]['calls']==events[-1]['calls']==0 and events[0]['role']==role,'analysis binding')
    demand([e['name'] for e in events[1:-1:2]]==[e['name'] for e in events[2:-1:2]]==ARMS,'path scope')
    items = events[-1]['files']
    demand(set(items)==set('CDFHJLPRSTUV') and items['P']['rows']==1485,'analysis tables')
    return inventory(root,items,'parquet',175*1024**2)


def matching(plan_pin,author,independent,pair_pin):
    start,stop = lines(read(STUDY/'pair01.jsonl',pair_pin))
    demand(start['event']=='START' and stop['event']=='PASS' and start['plan']==plan_pin
           and start['calls']==stop['calls']==0 and set(start['receipts'])==set(ROLES),'analysis pair')
    report = stop['details']
    for role,pin in zip(ROLES,(author,independent)):
        study(role,plan_pin,pin)
        path = BASE/f'S602_analysis_{role}_01/journal.jsonl'
        output = lines(read(path,pin))[-1]['files']
        demand(start['receipts'][role]==[pin,{k+'.parquet':v['sha'] for k,v in output.items()}],'pair inputs')
        demand(set(report)==set(output) and all(0<=report[k]['max_abs']<=2e-12
               and report[k]['rows']==r['rows'] for k,r in output.items()),'study deltas')
    return dict(rows=sum(x['rows'] for x in report.values()),maximum=max(x['max_abs'] for x in report.values()))


def aggregates(plan_pin,pair_pin,summary_pin):
    begin,end = lines(read(STUDY/'summary01.jsonl',summary_pin))
    demand(begin['event']=='START' and end['event']=='SUCCESS' and begin['calls']==end['calls']==0
           and begin['plan']==plan_pin and begin['pair']==pair_pin and begin['limit']==16*1024**2,
           'aggregate scope')
    demand(lines(read(STUDY/'pair01.jsonl',pair_pin))[-1]['event']=='PASS','analysis verification')
    keys = set(lines(read(STUDY/'synthetic01.jsonl',SYNTH))[-2]['summary'])
    items = end['files']
    demand(set(items)==keys and len(keys)==24 and all(items[k]['rows']==n for k,n in
           dict(pairs=38,support=608,composition=190,P=1485).items()),'aggregate tables')
    return inventory(BASE/'S602_report_01',items,'csv',16*1024**2-262144)


if __name__=='__main__':
    fn = {'fixtures':fixtures,'pair':pair,'plan':plan,'study':study,
          'matching':matching,'aggregates':aggregates}[sys.argv[1]]
    print(json.dumps(fn(*sys.argv[2:]),sort_keys=True,indent=2))
