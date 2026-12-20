"""Audit S5-06 artificial analysis receipts and Parquet metadata, without reopening trading data."""
from collections import Counter
from fractions import Fraction
from io import BytesIO
from itertools import permutations
import math
import sys

import pyarrow.parquet as pq

from audit_s506_matrix import MATRIX, METHOD, MIB, RESERVE, signature
from audit_s506_prefix import HERE, BASE, BOOKS, PINS, ROLES, demand, lines, read

FOLDER=HERE/'S5/study06'
KRUGI=HERE.parents[3]/'PhD_Vol_trading_gl3v_diap/docs/plany/diap/krugi'
FILES=set(('slices hours ticker_year dd loss_pairs trades tail clock rights funds opportunity units '
           'dividends scores risk moves differences composition windows shapes stages barriers components '
           'reserve attrition intersections season delay support exclusions funnel maxT path gap timing').split())
INPUTS={**PINS,'matrix':MATRIX}
CODE='04d0d5a6b1276c7e6e7e4a1edcd238d291f78b1ed989191515ed085d52f5dc28'


def bindings(data):
    demand(signature(data)==CODE and signature(data['matrix02'])==METHOD
           and signature(data['evidence'])==data['matrix02']['sources'],'analysis code')
    for key,pin in data.items():
        if key in ('matrix02','evidence'):
            continue
        if key.startswith('prior/'):
            filename=key.split('/')[1]
            parent=KRUGI if filename.startswith('revision_market_') else HERE/'S5/study'
            path=parent/filename
        else:
            path=HERE/'S5'/key
        read(path,pin)


def graph(rows):
    expected=set()
    for combined in (True,False):
        expected.update(permutations([b for b in BOOKS[1:] if b.startswith('E_')==combined],2))
    demand(len(rows)==len(expected)==288 and {(r['a'],r['b']) for r in rows}==expected,'graph coverage')
    values={}
    for row in rows:
        key=row['a'],row['b']
        for role in ROLES:
            x=tuple(map(Fraction,row[role]))
            demand(len(x)==4 and [(v>0)-(v<0) for v in x]==row['signs'],'axis signs')
            demand((min(x)>=0 and max(x)>0) is row['edge'],'dominance')
            values[key,role]=x
    for (a,b),role in values:
        forward=values[(a,b),role]
        backward=values[(b,a),role]
        demand(all(x==-y for x,y in zip(forward,backward)),'opposite differences')
        for c in BOOKS[1:]:
            if c!=a and (b,c) in expected:
                demand(all(x+y==z for x,y,z in zip(forward,values[(b,c),role],values[(a,c),role])),
                       'differences are not additive')
    return sum(r['edge'] for r in rows)


def decisions(mode,end):
    demand(set(end['maximum'])==FILES and all(math.isfinite(x) and 0<=x<=2e-12
            for x in end['maximum'].values()),'table tolerance')
    demand(set(end['signs'])=={'support','exclusions'},'sign groups')
    combined=Counter()
    for name,n in [('support',80),('exclusions',1640)]:
        counts=end['signs'][name]
        demand(sum(counts.values())==n and all(type(x) is int and x>0 for x in counts.values()),'sign counts')
        combined.update(counts)
    if mode=='matrix':
        demand(set(combined)=={'000','+00','-00'} and combined['000']==234
               and combined['+00']+combined['-00']==1486,'zero comparisons')
    else:
        demand(mode in PINS and combined=={'absent':1720},'no matched support')
    return graph(end['graph'])


def verify(mode,pin,prior):
    demand(mode in INPUTS,'artificial scope')
    num='02' if mode=='matrix' else '01'
    name=f'study506_{mode}_{num}'
    entries=lines(read(FOLDER/(name+'.jsonl'),pin))
    demand([r['event'] for r in entries]==['START']+(['STEP']*28+['PUBLISHED'])*2+['SUCCESS']
           and all(r['calls']==0 for r in entries),'order')
    start,end=entries[0],entries[-1]
    demand((start['mode'],start['num'],start['bound'],start['reserve'],start['pin'])==
           (mode,num,48*MIB,RESERVE,INPUTS[mode]),'scope')
    bindings(start['code'])
    demand(lines(read(BASE/f'candidate506_{mode}_{num}/wave.jsonl',INPUTS[mode]))[-1]['status']=='SUCCESS',
           'synthetic input')
    root=BASE/name
    demand({p.name for p in root.iterdir()}==set(ROLES),'role folders')
    used=prior+MIB
    layouts=[]
    for i,role in enumerate(ROLES):
        steps=entries[1+i*29:30+i*29]
        demand([r['book'] for r in steps[:-1]]==['input',*BOOKS,'comparisons']
               and all(r['role']==role for r in steps),'steps')
        pub=steps[-1]
        folder=root/role
        demand(set(pub['files'])==FILES and {p.name for p in folder.iterdir()}==
               {k+'.parquet' for k in FILES},'inventory')
        layout={}
        for key,f in pub['files'].items():
            file=folder/(key+'.parquet')
            buf=read(file,f['sha256'])
            demand(f['charged']==max(file.stat().st_blocks*512,len(buf))+4096 and
                   len(buf)==f['bytes'] and pq.read_metadata(BytesIO(buf)).num_rows==f['rows'],'size')
            layout[key]=f['rows']
            used+=f['charged']
        layouts.append(layout)
        demand(used==pub['charged'],'cumulative cost')
    demand(layouts[0]==layouts[1] and layouts[0]['support']==80 and layouts[0]['exclusions']==1640
           and layouts[0]['scores']==26,'role layouts')
    demand(end['charged']==used-prior and end['total']==used<=48*MIB,'total')
    count=decisions(mode,end)
    print(mode,len(FILES),sum(layouts[0].values()),count,max(end['maximum'].values()),used)
    return used


def check(pins):
    demand(len(pins)==3,'three synthetic receipts')
    used=0
    for mode,pin in zip(INPUTS,pins):
        used=verify(mode,pin,used)
    return used


if __name__=='__main__':
    check(sys.argv[1:])
