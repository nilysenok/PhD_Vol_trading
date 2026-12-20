"""External verification of S5CTRL publication metadata. No imports from strategy engines."""
import csv
from hashlib import sha256
import json
import re
import sys

from audit_c131 import HERE, demand, lines, read

S5 = HERE/'S5'
BASE = HERE.parents[2]/'data/run/strategy40/S5'
CHECK = '2d6a76944d9a23de9c4b240acc30c00b365dfc38b7711816681d0b31669213a8'
COUNT = 'e198b23432a340e90bbb6e90a4f9b698a4d5b1b588289b803df31dea8d0ea51c'
RELEASE = 'e91dcf575e49fa9c7f51116d870b7d2288bdc272066b943c82618ef0049d79d9'
RUNS = ['292d402418cbcef13954839ada3fb8f9fb760c448bf909dc4824b28db60804c5',
        'e65682816762a895f2dd76b6436e72265bd5943d6ada0fa1a94dfcb6fe4c68f9']
PAIR = '2ddbdad24687f3e4386b79326327723e524ace41bf3aece70953531dfb86ecb6'
NAMES = ['C118:CTRL-S5','C118:S5-1']
ROLES = ['author','independent']
HEADER = ('n,opisanie_ili_pravilo,R_sharpe_ew,R1_sharpe_ew,R2_sharpe_ew,R_dohodnost_pct,'
          'R_prosadka_pct,R_dolya_pribylnyh_dnej_pct').split(',')


def sha(data):
    return sha256(data).hexdigest()


def accounting(raw, calls, journal, mode, role, identities):
    prefix = raw.splitlines(keepends=True)
    records = list(csv.reader(raw.decode().splitlines(), strict=True))
    demand(len(prefix)==len(records)==3 and records[0]==HEADER, 'CSV shape')
    starts = journal[1:-1:2]
    demand([r['start'] for r in calls]==starts and [s['name'] for s in starts]==NAMES, 'CALL order')
    result = {}
    for i, start in enumerate(starts,1):
        aid = start['attempt_id']
        end = journal[2*i]
        demand(re.fullmatch('[a-f0-9]{32}',aid) and aid not in identities and
               end['attempt_id']==aid and end['name']==start['name'] and
               start['strategy']==end['strategy']=='S5','attempt identity')
        identities.add(aid)
        fields = ['attempt_id','run_id','provenance_sha256']
        label = '; '.join([start['name'],'START',mode,role]+[k+'='+start[k] for k in fields])
        demand(records[i]==[str(i),label]+['']*6, 'unregistered START')
        demand(calls[i-1]['csv']==sha(b''.join(prefix[:i+1])), 'CSV prefix')
        result[aid] = dict(name=start['name'],strategy='S5',terminal='SUCCESS')
    return result


def publication(root, events, mode, role, identities):
    demand([e['status'] for e in events]==['BOOT','CALL','CALL','PUBLISHED'], 'sequence')
    boot, first, second, pub = events
    pins, meta, summary = pub['files'], pub['meta'], pub['summary']
    demand(meta['mode']==mode and meta['synthetic'] is (mode!='R') and meta['ids']==NAMES and
           boot['role']==pub['role']==meta['role']==role and
           0<=pub['observed']<=pub['charged']<2**30, 'scope')
    demand(summary['status']==summary['integrity']=='PASS' and summary['attempts']==2 and
           summary['failed_attempts']==0 and summary['checked_tables']==76 and
           summary['saved_money_views']==5, 'summary')
    actual = {}
    for path in root.rglob('*'):
        demand(not path.is_symlink(),'symbolic link')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            actual[name] = sha(read(path))
    demand(pins==actual and len(actual)==90 and sum(p.endswith('.parquet') for p in pins)==76
           and pub['logical']==sum((root/k).stat().st_size for k in pins),'inventory')
    demand(pins['probe.bin']==pins['clone.bin']==sha(bytes(range(256))*256),'clone')
    raw_boot = read(root/'boot.jsonl')
    begin, done = lines(raw_boot)
    log = read(root/'selected/lifecycle.jsonl')
    events = lines(log)
    demand(begin['status']=='START' and done['status']=='SUCCESS' and
           begin['attempt_id']==done['attempt_id']=='BOOT' and
           boot['boot']==sha(raw_boot.splitlines(keepends=True)[0]),'BOOT')
    demand([e['status'] for e in events]==['RUN_START','START','SUCCESS','START','SUCCESS','RUN_SUCCESS'],
           'lifecycle')
    src, = lines(read(root/'selected/provenance.json'))
    uid = src['run_id']
    demand(uid==summary['run_id']==boot['run_id'] and uid not in identities and
           re.fullmatch('[a-f0-9]{32}',uid) and src['provenance']==meta,'provenance')
    identities.add(uid)
    demand(all(e['run_id']==uid and e['role']==role and e['provenance_sha256']==src['provenance_sha256']
               for e in [begin,done]+events), 'role or run')
    attempts = accounting(read(root/'attempts.csv'),[first,second],events,mode,role,identities)
    for start, end in zip(events[1:-1:2],events[2:-1:2]):
        folder = 'id_'+start['name'].encode().hex()+'_'+start['attempt_id']
        demand(lines(read(root/'selected'/folder/'START.json'))==[start] and
               end['manifest']==folder+'/manifest.json' and
               pins['selected/'+end['manifest']]==end['manifest_sha256'],'manifest')
    seal, = lines(read(root/'selected/completion.json'))
    prefix = b''.join(log.splitlines(keepends=True)[:-1])
    inner = {k[9:]:v for k,v in pins.items() if k.startswith('selected/') and
             k not in ('selected/completion.json','selected/lifecycle.jsonl')}
    demand(done['completion_sha256']==events[-1]['completion_sha256']==pins['selected/completion.json']
           and events[-1]['result_sha256']==pins['selected/result.json'] and
           seal==dict(attempts=attempts, inventory=inner, lifecycle_prefix_sha256=sha(prefix),
                      lifecycle_prefix_size=len(prefix)),'seal')
    print(mode,role,uid,len(pins),'files, 76 tables, 2 START, charge',pub['charged'])
    return meta['proof']


def fixtures():
    proof = lines(read(S5/'check05_04.jsonl',CHECK))
    demand([e['status'] for e in proof]==['START']+['TEST']*6+['PAIR']*2+['PASS'],'proof')
    demand(proof[0]['mode']=='SYNTHETIC' and proof[0]['version']=='04','fixtures only')
    for name,pin in proof[0]['sources']['files'].items():
        read(HERE.parents[3]/name,pin)
    demand('124 passed' in proof[1]['output'] and
           all(e['exit']==0 and sha(e['output'].encode())==e['digest'] for e in proof[1:7]),'tests')
    seen = set()
    for mode,item in zip(['cash','positive'],proof[7:9]):
        name = 'sample05_'+mode+'_04'
        root = BASE/name
        record = item['item']
        raw = read(S5/(name+'.jsonl'),record['sha256'])
        demand(raw==read(root/'wave.jsonl') and record['mode']==mode, 'journal')
        run = lines(raw)
        demand(len(run)==14 and run[0]['name']==name and run[-1]['status']=='SUCCESS','run')
        final = run[-1]['result']
        demand(record['counts']==final['ref'] and final['ref']['buys']==(119 if mode=='positive' else 0)
               and final['ref']['max_abs_table_delta']<=2e-12 and final['ctrl']['maximum']<=2e-12, 'pair')
        for role,setup,offset in zip(ROLES,[2,4],[5,9]):
            info = publication(root/role,run[offset:offset+4],mode,role,seen)
            demand(info['generated'] is True and info['inputs']==run[setup]['inputs'],'setup')
            original = root/'generated'/role/'writer'
            source, = original.glob('id_*/primary')
            demand(len(final['hashes'][role])==17,'witnesses')
            for table,pin in final['hashes'][role].items():
                read(source/(table+'.parquet'),pin)
    demand(len(seen)==12, 'unique identities')
    print('PASS',CHECK)


def approval(role, release, counts):
    name = 'S5CTRL_'+role+'_01'
    expected = dict(decision='GO', round='S5CTRL', role=role, attempt='01', proof_sha256=CHECK,
                    out='data/run/strategy40/S5/'+name, calls=2, cutoff='2021-12-30',
                    queue_sha256=release,counters=counts)
    demand(role in ROLES and re.fullmatch('[0-9a-f]{64}',release) and
           counts==[9459+2*ROLES.index(role),11091], 'counters')
    return expected


def receipt(release, *runs):
    """First S5CTRL wave only. The independent pass includes rechecking the author's receipt."""
    demand(len(runs) in (1,2), 'receipts')
    read(HERE/'S5_RELEASE.md',release)
    read(S5/'check05_04.jsonl',CHECK)
    _,last = lines(read(HERE/'C131_COUNT_02.jsonl',COUNT))
    demand(last['event']=='PASS' and last['current']==dict(S5=9459,S6=11091),'base')
    counts = [last['current'][k] for k in ('S5','S6')]
    seen = set()
    accepted = []
    for role, pin in zip(ROLES,runs):
        auth = approval(role,release,counts)
        name = 'S5CTRL_'+role+'_01'
        grant = read(HERE/(name+'.json'))
        demand(lines(grant)==[auth] and re.fullmatch('[0-9a-f]{64}',pin),'approval')
        root = BASE/name
        events = lines(read(root/'run.jsonl',pin))
        demand(len(events)==6 and events[0]['status']=='START' and events[-1]['status']=='SUCCESS'
               and events[0]['role']==events[-1]['role']==role and events[0]['grant']==sha(grant)
               and events[0]['proof']==CHECK,'role receipt')
        evidence = publication(root/role,events[1:-1],'R',role,seen)
        demand(evidence['approval']==auth and evidence['approval_sha']==sha(grant), 'grant binding')
        read(root/'run.jsonl',pin)
        accepted.append(dict(role=role,grant=sha(grant),receipt=pin,run=events[1]['run_id'],
                             registry=events[3]['csv'],ids=[r['start']['attempt_id'] for r in events[2:4]]))
        counts[0] += 2
    print('PASS',counts)
    return accepted,counts


def pair():
    roles, counts = receipt(RELEASE,*RUNS)
    raw = read(S5/'pair05_01.jsonl',PAIR)
    demand(read(BASE/'pair05_01.jsonl')==raw,'pair publication')
    begin,end = lines(raw)
    demand(begin['status']=='START' and end['status']=='SUCCESS' and begin['calls']==end['calls']==0
           and begin['grants']==[r['grant'] for r in roles] and begin['proof']==CHECK,'review scope')
    result = end['result']
    demand(result['runs']==[r['run'] for r in roles] and len(result['ctrl']['views'])==4 and
           result['ctrl']['maximum']==result['ref']['max_abs_table_delta']==0 and
           result['ref']['tables']==20 and result['ref']['rows']==3_709_783,'pair result')
    for role in ROLES:
        pins = result['hashes'][role]
        demand(len(pins)==17 and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins.values()),'witnesses')
    demand(counts==[9463,11091],'postcheck')
    return dict(event='PASS',previous=COUNT,prior=dict(S5=9459,S6=11091),proof=CHECK,review=PAIR,
                queue=RELEASE, publications=roles, starts=4, review_calls=0,
                current=dict(zip(['S5','S6'],counts)), N=sum(counts))


if __name__=='__main__':
    if sys.argv[1:]==['fixtures']:
        fixtures()
    elif sys.argv[1:] in (['pair'],['record']):
        computed = pair()
        path = HERE/'S5CTRL_COUNT_01.json'
        if sys.argv[1:]==['record']:
            with path.open('x') as out:
                print(json.dumps(computed,sort_keys=True,indent=2),file=out)
        raw = read(path)
        demand(json.loads(raw)==computed,'count mismatch')
        print('PAIR PASS',sha(raw))
    else:
        receipt(*sys.argv[1:])
