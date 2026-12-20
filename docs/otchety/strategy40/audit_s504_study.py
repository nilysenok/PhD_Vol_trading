"""Verify S5-04 study receipts, sealed layouts, and ordered pairs before release."""
from fractions import Fraction
from io import BytesIO
from itertools import permutations
import re
import sys

import pyarrow.parquet as pq

from audit_s504_pair import comparison
from audit_s504_run import BASE, BOOKS, CHECK, HERE, PINS, ROLES, decode, demand, digest, lines, read

MIB = 2**20
DIR = HERE/'S5/study04'
WITNESS = dict(num='01',
    cash='eefec9d29173294faf3cc768f5289320f991e3d48ac2bd4e7a5d4a47275feae9',
    positive='0229fa9338c200bf870d40e749ab2f0a6933b83e4c04efeffdf3491594dfbb7d',
    matrix='26b5cb2015517213599ba3d9245a95980fb7bb431e2f3c90f166e9c6dd7db944')
FIELDS = set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units '
              'dividends scores risk moves differences composition windows shapes states components '
              'amplitude attrition intersections season delay support exclusions funnel maxT').split())
AXES = ('sh','annual','dd','days')
PAIRS = set(permutations(BOOKS[2:14],2)) | set(permutations([BOOKS[1],*BOOKS[14:]],2))


def relations(records):
    pairs = {(r['a'],r['b']):r for r in records}
    demand(set(pairs)==PAIRS and len(pairs)==len(records)==288,'pair identity')
    differences = {}
    for (a,b),r in pairs.items():
        for role in ROLES:
            values = tuple(map(Fraction,r[role]))
            demand(len(values)==4 and list(map(str,values))==r[role],'canonical fractions')
            demand([(v>0)-(v<0) for v in values]==r['signs'],'order')
            demand(r['edge'] is (min(values)>=0 and max(values)>0),'edge')
            differences[a,b,role] = values
    for (a,b,role),v in differences.items():
        demand(all(x==-y for x,y in zip(v,differences[b,a,role])),'reciprocity')
        # All pairwise differences on a common axis must telescope to the same value.
        anchor='E_REF' if a.startswith('E_') else 'Q'
        if anchor not in (a,b):
            demand(all(x==y-z for x,y,z in zip(v,differences[anchor,b,role],
                                                differences[anchor,a,role])),'inconsistent triangle')
    return pairs


def verify(mode,sha,code,prior,approval=None):
    real = mode=='R'
    num = '01'
    name = f'study504_{mode}_{num}'
    entries = lines(read(DIR/(name+'.jsonl'),sha))
    first,end = entries[0],entries[-1]
    sequence = ['START']+(['STEP']*28+['PUBLISHED'])*2+['SUCCESS']
    demand([r['event'] for r in entries]==sequence and all(r['calls']==0 for r in entries),'sequence')
    grant,pin = approval if real else (None,PINS[mode])
    demand(first['mode']==mode and first['num']==num and first['code']==code and first['pin']==pin
           and first['approval']==grant and first['bound']==48*MIB
           and first['reserve']==(1024 if real else 9472)*MIB,'scope')
    demand(set(end['maximum'])==FIELDS and all(0<=v<=2e-12 for v in end['maximum'].values()),'tables')
    root = BASE/name
    demand({p.name for p in root.iterdir()}==set(ROLES),'roles')
    size,layouts = prior+MIB,[]
    for i,role in enumerate(ROLES):
        steps = entries[1+29*i:30+29*i]
        demand(all(r['role']==role for r in steps)
               and [r['book'] for r in steps[:-1]]==['input',*BOOKS,'comparisons'],'steps')
        pub,folder = steps[-1],root/role
        layout = {}
        demand(set(pub['files'])==FIELDS and {p.name for p in folder.iterdir()}==
               {k+'.parquet' for k in FIELDS},'inventory')
        for key,f in pub['files'].items():
            file = folder/(key+'.parquet')
            buf = read(file,f['sha256'])
            demand(f['charged']==max(file.stat().st_blocks*512,len(buf))+4096,'allocation')
            demand(len(buf)==f['bytes']<=f['charged'] and pq.read_metadata(BytesIO(buf)).num_rows
                   ==f['rows'],'size or footer')
            layout[key] = f['rows']
            size += f['charged']
        layouts.append(layout)
        demand(pub['charged']==size,'publication cost')
    demand(size==end['total']==prior+end['charged']<=48*MIB and layouts[0]==layouts[1],'totals')
    relations(end['graph'])
    print(mode,len(layout),sum(layout.values()),max(end['maximum'].values()),size)
    return size


def fixtures():
    code = lines(read(DIR/'study504_cash_01.jsonl',WITNESS['cash']))[0]['code']
    used = 0
    for mode in PINS:
        used = verify(mode,WITNESS[mode],code,used)
    demand(used==6283264,'synthetic total')
    return code


def permission(count,pair):
    comparison(count,pair)
    act = decode(read(HERE/'S504_COUNT_01.json',count))
    return dict(round='S504',mode='R',attempt='01',audit='01',approval='GO',calls=0,proof=CHECK,
                witness=WITNESS,pair=pair,count=count,pair_grant=digest(read(HERE/'S504_pair_01.json')),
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
