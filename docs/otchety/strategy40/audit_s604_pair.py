"""Verify the S6-04 pair and study without reading market data or trade values."""
import json
import re
import sys
from pathlib import Path

from audit_c131 import HERE, BASE, demand, lines, read
from audit_pair01 import C131, PRIMARY, TARGET, flags, object_data
from audit_s602_pair import inventory
from audit_s604_run import CHECK, PRIOR, PROOF, ROLES, digest

PAIR = HERE/'S6/rotation/pair_s604_01.jsonl'
STUDY = HERE/'S6/study04'
SYNTH = 'c5e8d9c5f5b1ed34a995f0c078cca2b67711202744a037712c00e899338cefaf'
ARMS = 'REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C'.split()
CENTERS = dict(A='LO',B='HI',C='BOX')
PARTS = ('R1','R2')


def requirements(arm):
    """Expand the specified controls into distinct group and payment keys."""
    h,dual,passive = 'H'+arm,'E_'+arm,'E_H'+arm
    strata = {}
    for pair in [(h,CENTERS[arm]),(h,'Q'),(arm,'Q'),(passive,'E_Q'),(dual,'E_Q')]:
        strata[pair] = ('both','right','bought_inside','bought_right')
    for pair in [(arm,h),(dual,passive)]:
        strata[pair] = ('common','early')
    strata[dual,'REF'] = ('right_day','bought_day')
    if arm=='B':
        strata['HB','ZB'] = ('left','right','bought_left','bought_right')
    keys = {f'S6-04:{a}~{b}:{part}:{k}' for a,b in strata for part in PARTS for k in ('K','X')}
    for name in (arm,dual):
        strata[name,'G'] = ('spare',)
        modes = ['early','margin','positive','clean_positive']
        if name==arm:
            modes.append('X_positive')
        keys.update(f'{k}_{name}_{part}' for k in modes for part in PARTS)
    for x in ('BW' if arm=='B' else arm):
        strata[x,CENTERS.get(x,'Q')] = ('D_left','D_right')
        keys.update(f'D_{x}_{part}' for part in PARTS)
    required = {f'{a}/{b}/{p}/{g}' for (a,b),classes in strata.items() for p in PARTS for g in classes}
    demand((len(keys),len(required))==((58,72) if arm=='B' else (52,60)),'key inventory')
    return keys,required


def screen(record):
    report,decisions = record['report'],record['decision']
    demand(record['calls']==0 and (report['views'],report['tables'],report['positions'])==(23,423,391)
           and set(report['trades'])==set(ARMS) and 0<=report['max_abs']<=2e-12,'comparison')
    demand(set(decisions)==set(CENTERS) and set(report['long'])==set(ARMS[1:]),'centers or timing')
    demand(all(type(n) is int and n>=0 for n in report['trades'].values())
           and all(type(n) is int and 0<=n<=report['trades'][k] for k,n in report['long'].items()),
           'six weekday observations')
    out = {}
    for arm,f in decisions.items():
        keys,required = requirements(arm)
        positive = flags(f['money'],keys)
        demand(set(f['books'])=={arm,'E_'+arm},'books')
        score,miss = {},set()
        for book,r in f['books'].items():
            score[book] = dict(primary=flags(r['primary'],PRIMARY),targets=flags(r['target'],TARGET))
            miss.update(book+'/'+k for k,v in r['primary'].items() if not v)
        demand(set(f['failed'])==miss and len(f['failed'])==len(miss),'failure reasons')
        missing = f['insufficient']
        demand(len(missing)==len(set(missing)) and set(missing)<=required,'support')
        stage = 'CONTINUE' if not miss and positive==len(keys) else 'REJECT'
        if missing:
            stage = 'INSUFFICIENT'
        hit = all(r['targets']==4 for r in score.values())
        demand(f['stage']==stage and f['all_targets'] is hit and f['later']=='NOT_RUN','gate')
        out[arm] = dict(scores=score,positive=positive,missing=len(missing),stage=stage)
    return dict(rows=report['rows'],maximum=report['max_abs'],centers=out,opportunities=report['opportunities'],
                over6={k:n for k,n in report['long'].items() if n})


def fixtures():
    proof = lines(read(PROOF,CHECK))
    out = {}
    for item in proof[-3:-1]:
        mode = item['kind']
        events = lines(read(BASE/f'S604_test_{mode}_01.jsonl',item['sha']))
        demand(events[0]['history']==0 and events[-1]['event']=='PASS','trial')
        out[mode] = screen(events[-2])
    return out


def count(pin):
    c = object_data(read(HERE/'S604_COUNT_01.json',pin))
    demand(c['event']=='PASS' and c['previous']==PRIOR and c['N']==20836 and
           c['current']==dict(S5=9639,S6=11197),'counters')
    pubs = c['publications']
    demand([p['role'] for p in pubs]==list(ROLES) and len({i for p in pubs for i in p['ids']})==40,'IDs')
    for p in pubs:
        demand(p['files']==486 and p['proof']==CHECK and len(p['ids'])==20 and p['strategy']=='S6'
               and p['grant']==digest(read(HERE/f"S604_{p['role']}_01.json")),'publication')
    return pubs


def pair(counter,pin):
    pubs = count(counter)
    grant = read(HERE/'S604_pair_01.json')
    rows = lines(read(PAIR,pin))
    demand([r['event'] for r in rows]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
                                        'COUNTS','MATCH','PASS'],'incomplete')
    runs = {p['role']:p['receipt'] for p in pubs}
    spec = dict(role='pair',attempt='01',round='S6-04:v1',calls=0,decision='GO',runs=runs,
                cutoff='2021-12-30',proof_sha256=CHECK,release_sha256=digest(read(HERE/'S604_RELEASE.md')),
                out=PAIR.relative_to(HERE.parents[2]).as_posix(),before=dict(S5=9639,S6=11197,N=20836))
    demand(object_data(grant)==spec==rows[0]['spec'] and rows[0]['go']==digest(grant) and
           rows[0]['calls']==0 and rows[5]['before']==spec['before'],'grant binding')
    for entry,p in zip(rows[1:3],pubs):
        demand(all(entry[k]==p[k] for k in ('role','files','charged')) and
               entry['pin']==p['receipt'],'role binding')
    previous = lines(read(HERE/'S6/preflight/pair02.jsonl',C131))[3:5]
    demand(rows[3:5]==previous and all(len(r['witness'])==17 for r in previous),'reference')
    expected = {key for f in rows[-2]['decision'].values() for key in f['money'] if key.startswith('S6-04:')}
    c = rows[5]
    demand(c['denominator']==dict(B7=128,B4=16) and set(c['corrections'])=={'B7','B4'},'grids')
    for grid,values in c['corrections'].items():
        demand(len(values)==100 and set(values)==expected and
               set(values.values())=={c['denominator'][grid]},'adjusted sign counts')
    return screen(rows[-2])


def projection(inventory):
    expected = set('review/family.json review/panels.parquet review/rights.parquet review/ranks.parquet '
                   'review/effects.parquet review/support.parquet selected/result.json'.split())
    for arm in ARMS:
        prefix = 'selected/id_'+('S6-04:'+arm).encode().hex()+'_'
        names = 'positions dni source_calendar rate ledger trades best5_selected decisions orders events'.split()
        if arm!='REF':
            names.append('campaigns')
        if arm=='Q':
            names.append('prefix')
        for name in names:
            pattern = prefix+'[a-f0-9]{32}/primary/'+name+r'\.parquet'
            key, = [k for k in inventory if re.fullmatch(pattern,k)]
            expected.add(key)
    demand(len(expected)==216,'analysis input count')
    return {k:inventory[k] for k in expected}


def plan(pair_pin,plan_pin):
    rows = lines(read(PAIR,pair_pin))
    data = object_data(read(STUDY/'plan01.json',plan_pin))
    trial = lines(read(STUDY/'synthetic01.jsonl',SYNTH))
    demand(rows[-1]['event']==trial[-1]['event']=='PASS' and data['fixtures']==SYNTH
           and data['pair']==pair_pin and data['calls']==0 and data['receipts']==rows[0]['spec']['runs']
           and data['method']=='S6-04:v1:R:MARKET_A_COUNTER_B2' and data['limit']==256*1024**2
           and len(data['code'])==66 and data['code']==trial[0]['code'] and set(data['files'])==set(ROLES),'plan')
    for name,key in data['code'].items():
        read(Path(name),key)
    for role in ROLES:
        pub = lines(read(BASE/f'S604_{role}_01/run.jsonl',data['receipts'][role]))[-2]
        demand(pub['event']=='PUBLISHED' and pub['charged']+data['limit']<=2**31,'budget')
        files = data['files'][role]
        demand(files==projection(pub['inventory']),'plan coverage')
    return dict(roles=len(ROLES),files=216,code=len(data['code']),calls=0)


def study(role,plan_pin,journal_pin):
    demand(role in ROLES,'role')
    name = f'S604_analysis_{role}_01'
    root = BASE/name
    grant = read(HERE/(name+'.json'))
    expected = dict(decision='GO',method='S6-04:v1:R:MARKET_A_COUNTER_B2',calls=0,
                    plan_sha256=plan_pin,role=role,out='data/run/strategy40/S6/'+name)
    demand(object_data(grant)==expected and read(STUDY/'plan01.json',plan_pin),'analysis scope')
    events = lines(read(root/'journal.jsonl',journal_pin))
    demand([e['event'] for e in events]==['START']+['BEGIN','DONE']*19+['SUCCESS']
           and events[0]['approval']==digest(grant) and events[0]['plan']==plan_pin
           and events[0]['calls']==events[-1]['calls']==0 and events[0]['role']==role,'analysis binding')
    demand([e['name'] for e in events[1:-1:2]]==[e['name'] for e in events[2:-1:2]]==ARMS,'path scope')
    items = events[-1]['files']
    demand(set(items)==set('CDFHJLPRSTUV') and items['P']['rows']==4617,'analysis tables')
    return inventory(root,items,'parquet',231*1024**2)


def matching(plan_pin,author,independent,pair_pin):
    start,stop = lines(read(STUDY/'pair01.jsonl',pair_pin))
    demand(start['event']=='START' and stop['event']=='PASS' and start['plan']==plan_pin
           and start['calls']==stop['calls']==0 and set(start['receipts'])==set(ROLES),'analysis pair')
    report = stop['details']
    for role,pin in zip(ROLES,(author,independent)):
        study(role,plan_pin,pin)
        path = BASE/f'S604_analysis_{role}_01/journal.jsonl'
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
    demand(set(items)==keys and len(keys)==29 and all(items[k]['rows']==n for k,n in
           dict(pairs=50,support=192,composition=350,P=4617,matched=172,omissions=100,scores=23).items()),'aggregate tables')
    return inventory(BASE/'S604_report_01',items,'csv',24*1024**2-262144)


if __name__=='__main__':
    fn = {'fixtures':fixtures,'pair':pair,'plan':plan,'study':study,
          'matching':matching,'aggregates':aggregates}[sys.argv[1]]
    print(json.dumps(fn(*sys.argv[2:]),sort_keys=True,indent=2))
