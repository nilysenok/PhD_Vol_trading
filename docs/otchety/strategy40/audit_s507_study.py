"""Only after a successful S5-07 comparison. Check the receipt and metadata, not trading rows."""
from fractions import Fraction
from io import BytesIO
from itertools import permutations
import math
import re
import sys
import pyarrow.parquet as pq

from audit_s507_run import BASE, BOOKS, HERE, ROLES, decode, demand, digest, lines, read, signature

METHOD='0ca360b1006ffdf53a5080c17d3230563ed6e60f06bbfba13c43134f523b1222'
FIXTURE='1de8db02abadb3fb132d580851f7e2a1c4d58960a56a36bbd3e9ff7544768964'
PAIR='07eb13c2d5c8cb5ac1a23682050260de76cbcad592cbe19c14da187bf35644f6'
PROOF='e8ddbfb9ce531502ec62de348f98395a052741fa8e903e7f5f1717e20d43996c'
COUNT='0807ecc8ad3fb24d7a6944c03e4e929a95398d44563351efd5a29f7f7ee8f005'
FOLDER=HERE/'S5/study07'
ROOT=BASE/'study507_R_01'
MIB=2**20
FILES=set(('scores clock slices hours ticker_year dd loss_pairs trades tail rights funds reserve delay '
           'opportunity units dividends windows barriers stages funnel path gap timing components risk '
           'moves differences composition intersections season maxT support exclusions shapes attrition '
           'complete cells margins exchange maxima targets').split())
SIZES=dict(scores=26,ticker_year=3094,support=80,complete=80,exclusions=1640)
STEPS=['input',*BOOKS,'comparisons']


def auth(approval,pair):
    count=decode(read(HERE/'S507_COUNT_01.json',COUNT))
    demand(count['event']=='PASS' and count['N']==21082 and len(count['publications'])==2,'N')
    def per(key):
        return {q['role']:q[key] for q in count['publications']}
    fixtures=lines(read(HERE/'S5/strict07/fixtures01.jsonl',FIXTURE))
    stamp=fixtures[0]
    demand(stamp['method']==signature(stamp['code'])==METHOD and fixtures[-1]['files']==246
           and fixtures[-1]['event']=='SUCCESS' and fixtures[-1]['total']==8568832,'fixtures')
    p,q=lines(read(BASE/'S507_pair_01.jsonl',pair))
    demand(p['status']=='START' and p['proof']==PROOF and p['pair']==PAIR and p['calls']==q['calls']==0
           and p['grants']==[per('grant')[r] for r in ROLES] and q['status']=='SUCCESS','pair')
    demand(approval==dict(round='S507',mode='R',attempt='01',audit='01',approval='GO',calls=0,
           proof=PROOF,witness=stamp['code']['witness'],runs=per('receipt'),grants=per('grant'),count=COUNT,
           pair=pair,pair_grant=PAIR,method=METHOD,test=FIXTURE),'grant')
    return stamp['code']


def graph(rows):
    names=BOOKS[1:]
    expected={(i,j) for i,j in permutations(names,2) if i.startswith('E_')==j.startswith('E_')}
    demand(len(rows)==len(expected)==288 and {(r['a'],r['b']) for r in rows}==expected,'book pairs')
    for role in ROLES:
        diff={}
        for r in rows:
            values=tuple(map(Fraction,r[role]))
            demand(len(values)==4 and [(v>0)-(v<0) for v in values]==r['signs'],'axis signs')
            demand((min(values)>=0 and max(values)>0) is r['edge'],'edge')
            diff[r['a'],r['b']]=values
        for (i,j),v in diff.items():
            first='E_REF' if i.startswith('E_') else 'Q'
            def offset(k):
                return (0,)*4 if k==first else diff[first,k]
            demand(v==tuple(b-a for a,b in zip(offset(i),offset(j))),'nonadditive')
    return sum(r['edge'] for r in rows)


def decisions(end):
    demand(set(end['maximum'])==FILES and all(math.isfinite(x) and 0<=x<=2e-12
            for x in end['maximum'].values()),'tolerance')
    a,b=end['checks']
    demand(a['chain']==b['chain'] and re.fullmatch('[a-f0-9]{64}',a['chain'])
           and a['signs']==b['signs']==end['signs'] and a['sides']==b['sides'],'arithmetic')
    demand(set(end['signs'])=={'support','complete','exclusions'},'sign groups')
    for key,counts in end['signs'].items():
        demand(sum(counts.values())==SIZES[key] and all(type(n) is int and n>0 and
               re.fullmatch(r'absent|[+0-]{3}',s) for s,n in counts.items()),'sign counts')
    expected=2*(80-end['signs']['support'].get('absent',0))
    demand(a['sides']==expected and all(0<=c['maximum']<=2e-12 for c in (a,b)),'levels')
    return graph(end['graph'])


def metadata(folder,receipt,used):
    demand(set(receipt['files'])==FILES and {p.name for p in folder.iterdir()}==
           {k+'.parquet' for k in FILES},'inventory')
    layout={}
    for key,info in receipt['files'].items():
        path=folder/(key+'.parquet')
        buf=read(path,info['sha256'])
        cost=max(len(buf),path.stat().st_blocks*512)+4096
        n=pq.read_metadata(BytesIO(buf)).num_rows
        demand(info==dict(rows=n,sha256=digest(buf),charged=cost,bytes=len(buf)),'metadata')
        used+=cost
        layout[key]=n
    demand(SIZES.items()<=layout.items() and used==receipt['charged']<=48*MIB,'size')
    return layout,used


def verify(act,pair,pin):
    demand(all(re.fullmatch('[a-f0-9]{64}',s) for s in (act,pair,pin)),'pins')
    approval=decode(read(FOLDER/'act01.json',act))
    code=auth(approval,pair)
    entries=lines(read(FOLDER/'study507_R_01.jsonl',pin))
    demand([r['event'] for r in entries]==['START']+(['STEP']*28+['PUBLISHED'])*2+['SUCCESS']
           and all(type(r['calls']) is int and r['calls']==0 for r in entries),'order')
    start,end=entries[0],entries[-1]
    demand((start['mode'],start['num'],start['bound'],start['reserve'],start['pin'])==
           ('R','01',48*MIB,10240*MIB,act) and start['approval']==approval and start['code']==code,'scope')
    demand({p.name for p in ROOT.iterdir()}==set(ROLES),'folders')
    layouts=[]
    used=MIB
    for i,role in enumerate(ROLES):
        entries_role=entries[1+i*29:30+i*29]
        demand([r['book'] for r in entries_role[:-1]]==STEPS and
               all(r['role']==role for r in entries_role),'steps')
        layout,used=metadata(ROOT/role,entries_role[-1],used)
        layouts.append(layout)
    demand(layouts[0]==layouts[1] and end['total']==end['charged']==used,'total')
    count=decisions(end)
    return dict(tables=len(FILES),rows=sum(layouts[0].values()),max_delta=max(end['maximum'].values()),
                edges=count,bytes=used,seconds=end['seconds'],signs=end['signs'],calls=0)


if __name__=='__main__':
    print(verify(*sys.argv[1:]))
