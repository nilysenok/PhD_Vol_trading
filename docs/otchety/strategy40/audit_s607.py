"""Cross-check only the three sealed synthetic S6-07 trials, with no simulation."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
import os
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read

PINS=dict(zip(('cash','oracle','matrix'),(
    '905b3c2c1ab24789cadf0995c120c7e7a73f3f841d039a06e16d9ff94c831cda',
    '402ed7331405649ca16476759768e7d74388800c80f8f88ce3c683f111d61135',
    '43a37c58f910cd4afb1412b02f3f43ca84191bfaf08656eb9776a42690255d10')))
SYMBOLS=set('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
RULES='Q AS AU AL AP A BH BL B CO CH C'.split()
KEYS=['CTRL','REF',*RULES,*('E_'+r for r in RULES)]
WEIGHT={'A~AS':5,'A~AP':2,'B~BH':2,'B~BL':5,'C~CO':2,'C~CH':4}
METHOD='b7b784981fdfb0fcf7abe9fe5930568e85804449d592b75ff44b73ac7f7fc24b'
SCALES=('original','fresh','exact')


def amount(row,w):
    a,b=map(Fraction,row['sums'])
    if w==0:
        demand(a==b==0 and all(row[k] is None for k in ('m1','m2','D','sign')),'empty')
        return a,b
    f=Fraction(10000,w)
    demand(row['D']==float(f*(a-b)) and row['m1']==float(f*a)
           and row['m2']==float(f*b) and row['sign']==(a>b)-(a<b),'amount')
    return a,b


def balanced(group,years,tickers,per_year):
    demand(set(group)=={'all'}|years|tickers,'deletions')
    sums={}
    for drop,r in group.items():
        n=len(years)-(drop in years)
        left=tickers-{drop}
        demand(r['weight']==len(left)*n*per_year,'matched mass')
        for side in ('left','right'):
            data=r[side]
            demand(data['enough'] and data['dates']==17*n and data['papers']==len(left),'support')
        if drop=='all':
            by_name=Counter()
            for ticker,cell,a,b,w in r['inventory']:
                demand(w==min(a,b)>0,'cell mass')
                by_name[ticker]+=w
            demand(by_name==dict.fromkeys(left,n*per_year),'name balance')
        sums[drop]=[]
        for axis in ('net','move'):
            item=r[axis]
            demand(item['stable'] and all(item[s]['sign']==item['sign'] for s in SCALES),'stability')
            for scale in SCALES:
                sums[drop].extend(amount(item[scale],r['weight']))
    for block in (years,tickers):
        for j,value in enumerate(sums['all']):
            demand(sum(sums[x][j] for x in block)==(len(block)-1)*value,'conservation')


def check_matching(groups,case):
    signs=Counter()
    for core,mass in WEIGHT.items():
        for part,years in [('R1',set(map(str,range(2015,2019)))),('R2',{'2019','2020','2021'})]:
            for prefix in ('','E_'):
                key=prefix+core.replace('~','~'+prefix)+':'+part
                r=groups[key]
                demand(set(r)==SYMBOLS|years|{'all'},'scope')
                if case=='matrix':
                    balanced(r,years,SYMBOLS,mass)
                else:
                    for z in r.values():
                        demand(z['weight']==0,'no mass')
                        for axis in ('move','net'):
                            demand(z[axis]['sign'] is None and z[axis]['stable'] is None,'unavailable')
                            for k in SCALES:
                                amount(z[axis][k],0)
                for z in r.values():
                    demand(z['move']['sign']==z['net']['sign'],'fee neutrality of matched difference')
                    signs[z['net']['sign']]+=1
    demand(len(groups)==24 and sum(signs.values())==516,'contrasts')
    return signs


def inspect(case,role,root,events,seen):
    pub=events[-1]
    demand(pub['role']==role and pub['charged']<=256*2**20,'role budget')
    actual={}
    size=0
    for p in root.rglob('*'):
        demand(not p.is_symlink(),'link')
        if p.is_file():
            raw=read(p)
            size+=len(raw)
            actual[str(p.relative_to(root))]=sha256(raw).hexdigest()
    demand(size==pub['logical'] and len(actual)==pub['entries']==611 and
           sum(k.endswith('.parquet') for k in actual)==548 and actual==pub['inventory'],'inventory')
    raw=read(root/'attempts.csv',actual['attempts.csv']).splitlines(True)
    demand(len(raw)==27,'registry')
    for i,k in enumerate(KEYS):
        r=events[i]
        start=r['start']
        uid=start['attempt_id']
        demand(start['status']=='START' and start['name']=='S6-07:'+k and
               start['inputs']==pub['bound'] and start['role']==r['role']==role,'binding')
        demand(uid not in seen and uid.encode() in raw[i+1] and
               sha256(b''.join(raw[:i+2])).hexdigest()==r['registry'],'ID or prefix')
        seen.add(uid)
    key='review/family.json'
    stats,=lines(read(root/key,actual[key]))
    demand(len(stats['rows'])==100 and sum(len(r['money']) for r in stats['decision'].values())==202,'gates')
    return check_matching(stats['match'],case)


def audit(log):
    seen=set()
    for case,pin in PINS.items():
        path=BASE/f'S607_{case}_01'
        events=lines(read(path/'wave.jsonl',pin))
        demand([r['event'] for r in events]==['START']+(['CALL']*26+['PUBLISHED'])*2+['PASS']
               and events[0]['history']==0 and events[0]['kind']==case,'not synthetic')
        demand(len(events[0]['code'])==54 and events[0]['hash']==METHOD,'sources')
        for k,h in events[0]['code'].items():
            file=(HERE/'S6/trajectory'/k).resolve(strict=True)
            demand(HERE in file.parents,'location')
            read(file,h)
        data=events[-1]['result']
        roles=[inspect(case,role,path/role,events[1+27*i:28+27*i],seen)
               for i,role in enumerate(('author','independent'))]
        demand(roles[0]==roles[1],'roles')
        for key in ('move','net'):
            demand(data[key]==dict(plus=roles[0][1],minus=roles[0][-1],zero=roles[0][0],
                                   absent=roles[0][None],disagree=0),'comparison of signs')
        demand((data['views'],data['tables'],data['positions'])==(29,538,493)
               and 0<=data['max_abs']<2e-12,'comparison')
        if case=='matrix':
            demand((data['insufficient'],data['dates'],data['papers'])==(0,51,17),'coverage')
        timer=data['sequential']
        cost=timer['sparse']+timer['index_seconds']
        demand(timer['books']==24 and 0<timer['seen']<=timer['bars'] and
               min(timer['full'],cost)>0,'timer')
        log('MATCH',case=case,pin=pin,charges=[events[i]['charged'] for i in (27,54)],
            signs=[roles[0][s] for s in (-1,0,1,None)],timing=timer,ratio=timer['full']/cost,
            elapsed=events[-1]['elapsed'],rows=data['rows'],error=data['max_abs'])
    demand(len(seen)==156,'ID count')
    log('PASS',files=3666,ids=len(seen),deletion_checks=2*24*3*2*2*2)


def run(name):
    demand(re.fullmatch('s607_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S6-07 artificial pair inventory, matching and deletion identities',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_s607.py','audit_c131.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])
