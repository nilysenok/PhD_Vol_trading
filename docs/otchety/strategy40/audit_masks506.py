"""Independently count common sign flips by joining bitsets for the two sample halves."""
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import os
import re
import sys

from audit_opening506 import RECEIPT, COUNT, HOME, HERE, demand, lines, read, table
from audit_s504_release import adjustment
from audit_c131 import unique

NARRATIVE='ffef847c01e782ff73a8bd474734d7e8b8b043a5553d3b20f46fe8e2118a5d88'
CONTROLS={'A':'TA','B':'BY','C':'TC'}
SCALE=10**12


def blocks(values,coarse):
    demand(len(values) in (3,4) and all(type(x)==int for x in values),'half')
    if not coarse:
        return values
    return [sum(values[:2]),sum(values[2:])]


def distribution(columns,dates,threshold):
    """Count sign choices by the set of comparisons attaining a common threshold."""
    demand(len(columns)==3 and len(set(map(len,columns)))==1 and dates>0,'shape')
    values=[(0,0,0)]
    for block in zip(*columns):
        values=[tuple(v+s*b for v,b in zip(prefix,block))
                for prefix in values for s in (-1,1)]
    return Counter(sum(1<<j for j,x in enumerate(v) if x*threshold.denominator>=
                       dates*threshold.numerator) for v in values)


def recount(years,dates,size):
    demand(len(dates)==7 and min(dates)>0 and size in (16,128) and
           len(years)==3 and all(len(r)==7 for r in years),'partition')
    parts=[([blocks(col[sl],size==16) for col in years],sum(dates[sl]))
           for sl in (slice(4),slice(4,7))]
    counts=[]
    for i in range(3):
        obs=min(Fraction(sum(cols[i]),n) for cols,n in parts)
        left,right=[distribution(cols,n,obs) for cols,n in parts]
        demand(sum(left.values())*sum(right.values())==size,'choices')
        hits=sum(n for b,n in left.items() if b&(1<<i))*sum(n for b,n in right.items() if b&(1<<i))
        joint=sum(n*m for b,n in left.items() for c,m in right.items() if b&c)
        demand(1<=hits<=joint<=size,'common masks')
        counts.append(dict(observed=float(obs/SCALE),raw=hits,maxT=joint))
    ranked=sorted(r['raw'] for r in counts)
    for r in counts:
        r['holm']=min(size,max(x*(3-j) for j,x in enumerate(ranked) if x<=r['raw']))
    return counts


def audit(log):
    log('INPUT',release=RECEIPT,narrative=NARRATIVE,counter=COUNT)
    state=json.loads(read(HERE/'S506_COUNT_01.json',COUNT),object_pairs_hook=unique)
    n=state['N']
    demand(state['current']==dict(S5=9743,S6=11235) and sum(state['current'].values())==n==20978,'N')
    proof=lines(read(HERE/'S5/audit06/narrative_R_01.jsonl',NARRATIVE))
    demand([r['event'] for r in proof]==['START','SCHEMA','SUCCESS'] and
           all(r['calls']==0 for r in proof) and proof[0]['publication']==RECEIPT and proof[1]['N']==n,'audit')
    for f,h in proof[2]['sha'].items():
        demand(len(read(HOME/f,h).splitlines())==proof[2]['lines'][f],'appendix')
    printed=read(HOME/'RISK.md',proof[2]['sha']['RISK.md']).decode().splitlines()
    stem=HOME/'published506_R_01'
    s,e=lines(read(stem.with_suffix('.jsonl'),RECEIPT))
    demand(s['scope']['count']==COUNT and e['event']=='SUCCESS','publication')
    t={k:table(stem,k,e['files'][k])[0] for k in ('slices','adjustment','maxT')}
    adjustment(dict(maxT=t['maxT'],search=t['adjustment']),n)
    data={(x['book'],x['label']):x for x in t['slices'] if x['group']=='year'}
    annual=[]
    yrs=list(map(str,range(2015,2022)))
    dates=[data['A',y]['dates'] for y in yrs]
    for k,b in CONTROLS.items():
        demand(all(data[k,y]['dates']==data[b,y]['dates']==d for y,d in zip(yrs,dates)),'dates')
        annual.append([round((Decimal(str(data[k,y]['net']))-Decimal(str(data[b,y]['net'])))*SCALE)
                       for y in yrs])
    lookup={(r['book'],r['masks']):r for r in t['adjustment']}
    for size in (128,16):
        for k,r in zip(CONTROLS,recount(annual,dates,size)):
            saved=lookup[k,size]
            demand(r['raw']==saved['n'] and r['maxT']==saved['nmax'] and
                   r['holm']==saved['holm']*size and abs(r['observed']-saved['observed'])<1e-18,'masks')
            bits=saved['binary']
            demand(2**(bits-1)<20*n<=2**bits and saved['search']==min(1,n*r['raw']/size),'search')
            score=f"{r['observed']*10000:.6f}".replace('.',',').replace('-','−')
            want=[k+'−'+CONTROLS[k],size,score,r['raw'],r['holm'],r['maxT'],'1,0000',bits]
            demand('| '+' | '.join(map(str,want))+' |' in printed,'print')
            log('MATCH',book=k,masks=size,**r)
    log('PASS',dates=dates,attempts=n,rows=len(lookup),appendices=len(proof[2]['sha']))


def run(name):
    demand(re.fullmatch('masks506_[0-9]{2}[.]jsonl',name),'scope')
    with (HERE/name).open('x') as out:
        def log(event,**fields):
            entry=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(entry,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',question='S5-06 paired annual signs on two periods',
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
            ('audit_masks506.py','audit_opening506.py','audit_s506_release.py','audit_s504_release.py',
             'audit_s504_totals.py','audit_c131.py')})
        try:
            audit(log)
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise


if __name__=='__main__':
    run(sys.argv[1])
