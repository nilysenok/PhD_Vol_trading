"""Independently verify the three artificial S5-06 releases. No historical input."""
from collections import Counter
from fractions import Fraction
import json
import sys

from audit_s504_release import adjustment, index
from audit_s504_totals import table
from audit_s506_matrix import MIB, RESERVE, signature
from audit_s506_prefix import HERE, BASE, BOOKS, ROLES, demand, lines, read
from audit_s506_study import FOLDER, FILES, CODE, check as studies

PROOF=dict(cash='200c9d8604a26b6263b4bd4c2fef865150b790f83981f59a1daf36cb192286c5',
           positive='7400caa34fc390381bc4834fd22c37c6e3be419dc71c159e6012b458c6ff8ac2',
           matrix='c9f3bff67ca5627b332cec70e1cc71d6aa0e87ae6e93bc950ab065037b90ecbd')
RELEASE='94f404af3931d6f82f4bc83dd3ca47ad7f89beb0311a20f091f85576295a21c9'
HOME=HERE/'S5/report06'
FIELDS=FILES|{'fronts','stage','adjustment'}
PAIRS={'A':'TA','B':'BY','C':'TC'}
AXES=('sh','annual','dd','days')


def sign(x):
    return int(x>0)-int(x<0)


def contrast(r):
    if not r['weight']:
        demand(all(r[k] is None for k in ('means','sign','fresh','exact','contrast','agreement')),
               'missing estimates')
        return 'absent'
    a,b=[list(map(Fraction,row)) for row in json.loads(r['means'])]
    demand(len(a)==len(b)==3,'width')
    diff=[y-x for x,y in zip(a,b)]
    flags=list(map(sign,diff))
    demand(flags==[r['sign'],r['fresh'],r['exact']] and float(diff[0])==r['contrast']
           and (len(set(flags))==1)==r['agreement'],'signs')
    for j,key in enumerate(('prefix','within')):
        x,y=map(Fraction,json.loads(r[key]))
        demand(y-x==diff[j]-diff[j+1] and x==a[j]-a[j+1],'starting balance')
    return ''.join({-1:'-',0:'0',1:'+'}[i] for i in flags)


def report(tables,source):
    scores=index(tables['scores'],['book'],{(b,) for b in BOOKS})
    pairs=index(tables['fronts'],['a','b'],{(r['a'],r['b']) for r in source['graph']})
    for r in source['graph']:
        a,b=r['a'],r['b']
        pair=pairs[a,b]
        demand(pair['edge']==r['edge'],'edge')
        for i,k in enumerate(AXES):
            amount=Fraction(scores[b,][k])-Fraction(scores[a,][k])
            demand(pair['sign_'+k]==sign(amount)==r['signs'][i] and str(amount)==r['author'][i],
                   'score difference')
            for role in ROLES:
                demand(pair[role+'_'+k]==r[role][i],'exact difference')
    for kind in ('support','exclusions'):
        demand(dict(Counter(map(contrast,tables[kind])))==source['signs'][kind],'support signatures')
    demand(sum(r['required'] for r in tables['support'])==44,'mandatory contrasts')
    adjustment(dict(maxT=tables['maxT'],search=tables['adjustment']),None)
    expected={(prefix+a,prefix+b,p) for a,b in PAIRS.items() for prefix in ('','E_') for p in ('R1','R2')}
    stages=index(tables['stage'],['book','control','part'],expected)
    money={(r['a'],r['b'],r['part']):r for r in tables['differences']}
    demand(len(money)==len(tables['differences']),'duplicate money')
    for key,item in stages.items():
        r=money[key]
        for field in ('net','x','k','clean','gross'):
            demand(item[field]==r['xs' if field=='x' else field],'stage money')
        demand(item['target']==sum(scores[key[0],]['target_'+k] for k in AXES),'threshold count')


def release(mode,pin,prior,cost):
    demand(mode in PROOF,'synthetic only')
    number='02' if mode=='matrix' else '01'
    name=f'published506_{mode}_01'
    start,end=lines(read(BASE/(name+'.jsonl'),pin))
    demand(start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0
           and start['scope']==dict(round='S506',mode=mode,trial=number,num='01',
                                    audit=PROOF[mode],calls=0,N=None),'release scope')
    demand(start['study']==CODE and start['reserve']==RESERVE and start['cap']==16*MIB
           and signature(start['code'])==RELEASE,'release method')
    for key,digest in start['code'].items():
        read(HOME/key,digest)
    demand(end['graph']=='AGREE' and end['edge_changes']==end['coordinates']==0,'strict consistency')
    folder=BASE/name
    demand(folder==folder.resolve() and set(end['files'])==FIELDS and
           {p.name for p in folder.iterdir()}=={k+'.jsonl' for k in FIELDS},'inventory')
    journal=lines(read(FOLDER/f'study506_{mode}_{number}.jsonl',PROOF[mode]))
    published,=[r for r in journal if r['event']=='PUBLISHED' and r['role']=='author']
    tables={}
    used=65536
    for name,item in end['files'].items():
        if name in FILES:
            demand(item['rows']==published['files'][name]['rows'],'export coverage')
        tables[name],size=table(folder,name,item)
        used+=size
    demand(used==end['charged'] and prior+used==end['used']<=16*MIB and
           cost+prior+used==end['total']<=64*MIB,'storage')
    report(tables,journal[-1])
    print(mode,len(tables),sum(map(len,tables.values())),used,end['total'])
    return prior+used


def verify(pins):
    demand(len(pins)==3,'three synthetic releases')
    cost=studies(list(PROOF.values()))
    used=0
    for mode,pin in zip(PROOF,pins):
        used=release(mode,pin,used,cost)
    return cost,used


if __name__=='__main__':
    verify(sys.argv[1:])
