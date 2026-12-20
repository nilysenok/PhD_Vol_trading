"""Cross-check only the three sealed synthetic S6-06 trials, with no simulation."""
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
    '6efc0986ab91b820d56b2989551798837654ac48a5bc8281e4ecad3797ef8c04',
    'bcbe99778b69d6f3b651a3ce132e941fe5d3b50f8de52fa178b258ab24d85e76',
    '09290a0e9568608d6d0cb2baed368262abe79c7ed905516b2b69039640647004')))
SYMBOLS=set('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
RULES='Q T RH Z AD A BZ B CP CF CU C'.split()
KEYS=['CTRL','REF',*RULES,*('E_'+r for r in RULES)]
WEIGHT={'A~Z':5,'A~AD':4,'B~RH':6,'B~BZ':5,'C~CF':5,'C~CU':4}
SCALES=('original','fresh','exact')


def amount(row):
    x=Fraction(int(row['num']),int(row['den']))
    demand(float(x)==row['D'] and (x>0)-(x<0)==row['sign'],'sign')
    return x


def balanced(group,years,tickers,per_year):
    # Every name has the same 17 examples each year. Removing one year or
    # one name gives an exact jackknife average equal to the full contrast.
    demand(set(group)=={'all'}|years|tickers,'omission keys')
    for drop,r in group.items():
        n=len(years)-(drop in years)
        left=tickers-{drop}
        demand(r['weight']==len(left)*n*per_year,'matched mass')
        by_name=Counter()
        for ticker,cell,a,b,w in r['inventory']:
            demand(w==min(a,b)>0,'cell mass')
            by_name[ticker]+=w
        demand(by_name==dict.fromkeys(left,n*per_year),'name balance')
        demand(r['stable'] is True and all(r[s]['sign']==r['sign'] for s in SCALES),'stability')
    for scale in SCALES:
        values={k:amount(r[scale]) for k,r in group.items()}
        for deletions in (years,tickers):
            demand(sum(values[k] for k in deletions)==values['all']*len(deletions),'jackknife')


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
                    demand(all(z['weight']==0 and z['sign'] is None and
                               all(set(z[s].values())=={None} for s in SCALES)
                               for z in r.values()),'no common mass')
                if prefix:
                    demand(r==groups[core+':'+part],'evening absent')
                signs.update(z['sign'] for z in r.values())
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
        demand(start['status']=='START' and start['name']=='S6-06:'+k and
               start['inputs']==pub['bound'] and start['role']==r['role']==role,'binding')
        demand(uid not in seen and uid.encode() in raw[i+1] and
               sha256(b''.join(raw[:i+2])).hexdigest()==r['registry'],'ID or prefix')
        seen.add(uid)
    key='review/family.json'
    stats,=lines(read(root/key,actual[key]))
    demand(len(stats['rows'])==124 and sum(len(r['money']) for r in stats['decision'].values())==202,'gates')
    return check_matching(stats['match'],case)


def audit(log):
    seen=set()
    for case,pin in PINS.items():
        path=BASE/f'S606_{case}_01'
        events=lines(read(path/'wave.jsonl',pin))
        demand([r['event'] for r in events]==['START']+(['CALL']*26+['PUBLISHED'])*2+['PASS']
               and events[0]['history']==0 and events[0]['kind']==case,'not synthetic')
        demand(len(events[0]['code'])==33,'sources')
        for k,h in events[0]['code'].items():
            roots=(HERE,HERE/'S6',HERE/'S6/morning',HERE/'S5/peer606')
            matches=[p/k for p in roots if (p/k).is_file() and sha256(read(p/k)).hexdigest()==h]
            demand(len(matches)==1,'source '+k)
        data=events[-1]['result']
        roles=[inspect(case,role,path/role,events[1+27*i:28+27*i],seen)
               for i,role in enumerate(('author','independent'))]
        demand(roles[0]==roles[1] and roles[0][1]==data['plus'] and roles[0][None]==data['absent']
               and data['disagree']==0,'roles')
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
    log('PASS',files=3666,ids=len(seen),deletion_checks=2*24*3*2)


def run(name):
    demand(re.fullmatch('s606_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S6-06 artificial pair inventory, matching and deletion identities',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_s606.py','audit_c131.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])
