"""Cross-check only released S5-04 totals and the signed study graph."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import fsum
import sys

from audit_s504_study import (AXES,BASE,BOOKS,DIR,FIELDS,HERE,MIB,PAIRS,PINS,ROLES,
                             WITNESS,demand,fixtures,lines,read,relations)

PUBLISHED = dict(cash='9899194c678c7940ce9fcd16b4c64eb77f70c4ea05b13f55f555e4b8d22aeec0',
                 positive='367267dcf7427a17686f407bedec3dd4a575f3e7147d7df84c3112fc834b7d56',
                 matrix='e9d85b427378e1e5bac28510baa031867f489ca8b0ed2251fbef8ed0288ff0ea')
EXTRA = {'dominance','margins','stage','search'}
PARTS = ('R','R1','R2')


def table(folder,name,spec):
    path=folder/(name+'.jsonl')
    raw=read(path,spec['sha'])
    header,*body=lines(raw)
    keys=header['columns']
    demand(len(raw)==spec['bytes'] and len(body)<500 and len(keys)==len(set(keys)),'layout')
    data=[]
    for group in body:
        for record in group:
            demand(len(record)==len(keys),'width')
            data.append(dict(zip(keys,record)))
    demand(len(data)==header['rows']==spec['rows'],'rows')
    return data,4096+max(len(raw),path.stat().st_blocks*512)


def sign(x):
    return int(x>0)-int(x<0)


def contrast(r):
    labels=['','fresh_','exact_']
    fields=[key+field for key,field in product(labels,('num','den','sign'))]
    corrections=['prefix_no','prefix_yes','within_no','within_yes']
    if r['weight']==0:
        demand(all(r[k] is None for k in [*fields,*corrections,'contrast','agreement']),'empty result')
        return None
    demand(r['weight']>0,'mass')
    results=[]
    for k in labels:
        n,d=r[k+'num'],r[k+'den']
        x=Fraction(int(n),int(d))
        demand(str(x.numerator)==n and str(x.denominator)==d and sign(x)==r[k+'sign'],'ratio')
        results.append(x)
    a,b,c=results
    p,q,u,v=(Fraction(r[k]) for k in corrections)
    demand(a-b==q-p and b-c==v-u,'posting effects')
    demand(float(a)==r['contrast'] and (sign(a)==sign(b)==sign(c)) is r['agreement'],'agreement')
    return r['agreement']


def graph(scores,pairs,expected):
    by_name={r['book']:r for r in scores}
    demand(len(scores)==len(by_name)==26 and set(by_name)==set(BOOKS),'scores')
    sealed=relations(expected)
    demand(len(pairs)==288 and {(r['a'],r['b']) for r in pairs}==PAIRS,'graph keys')
    for r in pairs:
        a,b=r['a'],r['b']
        saved=sealed[a,b]
        demand(r['edge'] is saved['edge'],'published dominance')
        for i,k in enumerate(AXES):
            amount=Fraction(by_name[b][k])-Fraction(by_name[a][k])
            demand(r['sign_'+k]==sign(amount)==saved['signs'][i],'published sign')
            for role in ROLES:
                demand(r[role+'_'+k]==saved[role][i],'published fraction')
            demand(str(amount)==saved['author'][i],'score subtraction')


def flows(slices,differences):
    # differences.b names the second book. The numeric bar body is only in slices.b.
    keys=[r for r in slices if r['group'] in ('total','part')]
    totals={(r['book'],r['label']):r for r in keys}
    demand(len(keys)==78 and set(totals)==set(product(BOOKS,PARTS)),'totals')
    arms={(r['a'],r['b']) for r in differences}
    demand(len(arms)==58 and len(differences)==174 and
           {((r['a'],r['b']),r['part']) for r in differences}==set(product(arms,PARTS)),'pairs')
    errors=[]
    for r in differences:
        x,y=(totals[r[k],r['part']] for k in ('a','b'))
        delta={k:x[k]-y[k] for k in ('gn','gi','b','dv','net','exp','rf','xs','fee','forced','open_day')}
        gross=fsum(delta[k] for k in ('gn','gi','b','dv'))
        for k,v in delta.items():
            if k!='b':
                errors.append(abs(r[k]-v))
        errors.extend([abs(r['gross']-gross),abs(r['net']-(gross-delta['fee'])),
                       abs(r['xs']-(delta['net']-delta['rf'])),
                       abs(r['clean']-(delta['net']-delta['forced']-delta['open_day'])),
                       abs(r['net']-(r['entry_net']-r['transfer']))])
    demand(all(x<=2e-12 for x in errors),'gross or net')
    return len(errors),max(errors)


def publication(mode,pin,prior,cost):
    demand(mode in PINS and PUBLISHED[mode]==pin,'scope')
    name=f'published504_{mode}_01'
    folder=BASE/name
    start,end=lines(read(BASE/(name+'.jsonl'),pin))
    demand(start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0
           and start['scope']==dict(N=None,mode=mode,trial='01',audit=WITNESS[mode])
           and start['approval'] is None and end['graph']=='AGREE','receipt')
    for file,h in start['code'].items():
        demand('/' not in file and file.endswith('.py'),'code name')
        read(HERE/'S5/report04'/file,h)
    demand(folder==folder.resolve() and set(end['files'])==FIELDS|EXTRA and
           {p.name for p in folder.iterdir()}=={k+'.jsonl' for k in FIELDS|EXTRA},'inventory')
    tables={}
    used=65536
    for name,spec in end['files'].items():
        tables[name],size=table(folder,name,spec)
        used+=size
    demand(used==end['charged'] and used+prior==end['used']<=16*MIB and
           used+prior+cost==end['total']<=64*MIB,'receipt cost')
    study=lines(read(DIR/f'study504_{mode}_01.jsonl',WITNESS[mode]))
    graph(tables['scores'],tables['dominance'],study[-1]['graph'])
    checks,err=flows(tables['slices'],tables['differences'])
    sets={}
    for k,n in [('support',100),('exclusions',2050)]:
        demand(len(tables[k])==n,'scope of comparisons')
        sets[k]=dict(Counter(contrast(r) for r in tables[k]))
        if mode=='matrix':
            m=19 if k=='support' else 370
            affected=Counter((r['sign'],r['fresh_sign'],r['exact_sign']) for r in tables[k]
                             if r['agreement'] is False)
            demand(affected=={(-1,0,0):m,(1,0,0):m} and None not in sets[k],'sign change counts')
        else:
            demand(sets[k]=={None:n},'missing support')
    print(mode,sum(map(len,tables.values())),checks,err,sets,used,end['total'])
    return end['used']


def audit():
    fixtures()
    used=0
    cost=lines(read(DIR/'study504_matrix_01.jsonl',WITNESS['matrix']))[-1]['total']
    for mode,pin in PUBLISHED.items():
        used=publication(mode,pin,used,cost)
    demand(used==6676480 and used+cost==12959744,'cohort totals')


if __name__=='__main__':
    demand(sys.argv[1:]==['fixtures'],'fixtures only')
    audit()
