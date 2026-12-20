"""Verify S5-03 study receipts and all paired order relations, without decoding books."""
from fractions import Fraction
from io import BytesIO
from itertools import permutations
import json
import re
import sys

import pyarrow.parquet as pq

from audit_s503_pair import comparison
from audit_s503_run import BASE,BOOKS,CHECK,HERE,PINS,ROLES,decode,demand,digest,lines,read

MIB = 2**20
DIR = HERE/'S5/study03'
WITNESS = dict(num='02',
    cash='fe49783a97870c8c133d6d6063e5d4f8deaab932aad6d89e438675ee222034d3',
    positive='13061356409248e34421e566417452b66a3214dde65764092c9af704f3a6e05a',
    matrix='36f2a63591273e7ac9b9c417f88944d4f528795936fc7ec179f2fd2eb638d63e')
FAILED = '63bc084eadbfb05855a12ed38e49e15f2102de5fead86453e7299c106fa250dd'
FIELDS = set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units '
              'dividends scores risk moves differences composition windows orders crossing record '
              'intersections season delay support exclusions funnel maxT').split())
AXES = ('sh','annual','dd','days')
KNOWN = {('AR','CP'),('A','CP'),('BR','CP'),('B','CP'),('E_AR','E_A')}
PAIRS = set(permutations(BOOKS[2:13],2)) | set(permutations([BOOKS[1],*BOOKS[13:]],2))


def amount(field):
    value,sign = field
    x = Fraction(value)
    demand(str(x)==value and (x>0)-(x<0)==sign,'sign')
    return x


def relations(events,mode):
    fields = events[-18]['delta']
    demand(set(fields)==set(BOOKS),'scores')
    changes = {book:[amount(metrics[k]) for k in AXES] for book,metrics in fields.items()}
    for book,metrics in fields.items():
        for key,v in metrics.items():
            shift = amount(v)
            if key.startswith(('target_','gate_')) or key in ('trades','removed'):
                demand(shift==0,'decision')
            elif key!='dominated':
                demand(abs(shift)<=2e-12,'field precision')
    records = [r for x in events[-17:-1] for r in x['rows']]
    data = {(r['target'],r['other']):r for r in records}
    demand(set(data)==PAIRS and len(records)==len(PAIRS)==242,'ordered pairs')
    conflicts = set()
    gaps = {}
    for (a,b),r in data.items():
        edges = []
        for side in ROLES:
            row = r[side]
            demand(len(row['diff'])==len(row['sign'])==4,'four axes')
            delta = [amount(p) for p in zip(row['diff'],row['sign'])]
            edge = min(delta)>=0 and max(delta)>0
            demand(row['edge'] is edge,'dominance')
            gaps[a,b,side] = delta
            edges.append(edge)
        demand(r['unanimous'] is all(edges),'joint decision')
        left,right = [gaps[a,b,role] for role in ROLES]
        demand(all(t-s==y-x for s,t,x,y in zip(left,right,changes[a],changes[b])),'role delta')
        if edges[0]!=edges[1]:
            demand(mode=='matrix' and (a,b) in KNOWN and edges==[False,True]
                   and left[1]==Fraction(-1,2**(47 if a=='E_AR' else 52)) and right[1]==0,
                   'unexpected disagreement')
            conflicts.add((a,b))
        demand(r['status']==('AGREE' if edges[0]==edges[1] else 'FRONT_DISAGREEMENT'),'edge status')
    demand(conflicts==(KNOWN if mode=='matrix' else set()),'conflicts')
    for (a,b,side),gap in gaps.items():
        demand(gap==[-x for x in gaps[b,a,side]],'reverse')
    for a in BOOKS[1:]:
        demand(amount(fields[a]['dominated'])==sum(x==a for x,y in conflicts),'count')
    status = 'FRONT_DISAGREEMENT' if conflicts else 'AGREE'
    whole = dict(status=status,count=len(conflicts),pairs=records,fields=fields)
    payload = (json.dumps(whole,sort_keys=True,separators=(',',':'))+'\n').encode()
    demand(events[-1]['graph']==dict(status=status,count=len(conflicts),sha256=digest(payload)),'graph')
    return status


def verify(mode,sha,code,prior,approval=None):
    real = mode=='R'
    num = '01' if real else '02'
    name = f'study503_{mode}_{num}'
    entries = lines(read(DIR/(name+'.jsonl'),sha))
    first,end = entries[0],entries[-1]
    sequence = ['START']+(['STEP']*26+['PUBLISHED'])*2+['FIELDS']+['RELATIONS']*16+['SUCCESS']
    demand([r['event'] for r in entries]==sequence and all(r['calls']==0 for r in entries),'sequence')
    grant,pin = approval if real else (None,PINS[mode])
    demand(first['mode']==mode and first['num']==num and first['code']==code and first['pin']==pin
           and first['approval']==grant and first['bound']==64*MIB
           and first['reserve']==(1024 if real else 3328)*MIB,'scope')
    demand(set(end['maximum'])==FIELDS and all(0<=v<=2e-12 for v in end['maximum'].values()),'tables')
    root = BASE/name
    demand({p.name for p in root.iterdir()}==set(ROLES),'roles')
    size,layouts = prior+MIB,[]
    for i,role in enumerate(ROLES):
        steps = entries[1+27*i:28+27*i]
        demand(all(r['role']==role for r in steps)
               and [r['book'] for r in steps[:-1]]==['input',*BOOKS,'comparisons'],'steps')
        pub,folder = steps[-1],root/role
        layout = {}
        demand(set(pub['files'])==FIELDS and {p.name for p in folder.iterdir()}==
               {k+'.parquet' for k in FIELDS},'inventory')
        for key,f in pub['files'].items():
            buf = read(folder/(key+'.parquet'),f['sha256'])
            demand(len(buf)==f['bytes']<=f['charged'] and pq.read_metadata(BytesIO(buf)).num_rows
                   ==f['rows'],'size or footer')
            layout[key] = f['rows']
            size += f['charged']
        layouts.append(layout)
        demand(pub['charged']==size,'publication cost')
    demand(size==end['total']==prior+end['charged']<=64*MIB and layouts[0]==layouts[1],'totals')
    status = relations(entries,mode)
    print(mode,status,sum(layout.values()),max(end['maximum'].values()),size)
    return size


def fixtures():
    failed = lines(read(DIR/'study503_matrix_01.jsonl',FAILED))
    receipts = [v for v in failed if v['event']=='PUBLISHED']
    demand(failed[-1]['event']=='ERROR' and 'scores dominated' in failed[-1]['reason'],'prior stop')
    matrix = lines(read(DIR/'study503_matrix_02.jsonl',WITNESS['matrix']))
    demand([q['files']['scores']['sha256'] for q in receipts]==[
           q['files']['scores']['sha256'] for q in matrix if q['event']=='PUBLISHED'],'score drift')
    used = receipts[-1]['charged']+MIB
    code = matrix[0]['code']
    for mode in PINS:
        used = verify(mode,WITNESS[mode],code,used)
    return code


def permission(count,pair):
    comparison(count,pair)
    act = decode(read(HERE/'S503_COUNT_01.json',count))
    return dict(round='S503',mode='R',attempt='01',audit='01',approval='GO',calls=0,proof=CHECK,
                witness=WITNESS,pair=pair,count=count,pair_grant=digest(read(HERE/'S503_pair_01.json')),
                runs={v['role']:v['receipt'] for v in act['publications']},
                grants={v['role']:v['grant'] for v in act['publications']})


if __name__=='__main__':
    action,*args = sys.argv[1:]
    demand(all(re.fullmatch('[a-f0-9]{64}',v) for v in args),'SHA')
    if action=='fixtures' and not args:
        fixtures()
    elif action=='study' and len(args)==4:
        count,pair,grant,receipt = args
        approval = permission(count,pair)
        demand(decode(read(DIR/'act01.json',grant))==approval,'approval')
        verify('R',receipt,fixtures(),0,(approval,grant))
    else:
        raise ValueError('fixtures | study COUNT PAIR ACT RECEIPT')
