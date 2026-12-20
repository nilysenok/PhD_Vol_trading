"""Print independent summary of fourth triad. Read only the pinned audit receipt."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction as Q
import json
from itertools import product
import sys

from audit_c131 import HERE, read, demand
from audit_triple04b import LABELS, PREFIX, PARTS

PIN='147bba66f04760d6818461d99b3023998e11e40e51b666e448774a63935b2b04'


def fmt(q):
    return f'{D(q.numerator)/D(q.denominator):.4f}'.replace('.',',').replace('-','−')


def summarize(rows):
    grouped=defaultdict(list)
    for r in rows:
        net,fee,gross=(Q(r[m]) for m in ['net','fee','gross'])
        pairs=[tuple(map(Q,a)) for a in r['annual'].values()]
        demand(set(r['annual'])==set(PARTS[r['part']]),'year list')
        demand(gross==net+fee and sum(x for x,_ in pairs)==net and sum(f for _,f in pairs)==fee,'amount')
        demand(r['negative']==sum(x<0 for x,_ in pairs)
               and r['positive_gross']==sum(x+f>0 for x,f in pairs),'signs')
        demand(0<=r['negative_deletions']<=r['count']==17*len(pairs),'deletions')
        grouped[r['study'],r['book']].append(r)
    demand(list(grouped)==[(s,n) for s,names in LABELS.items() for n in names],'names')
    for key,rs in grouped.items():
        demand([r['part'] for r in rs]==['R1','R2'],'splits')
        a,b=[Q(r['net']) for r in rs]
        fee=sum(Q(r['fee']) for r in rs)
        gross=a+b+fee
        cutoff=fmt(5*gross/fee) if fee>0 and gross>0 else '—'
        drop=sum(r['negative_deletions'] for r in rs)
        vals=[key[0],key[1],*[fmt(100*q) for q in (a,b,gross,fee,a+b)],cutoff,str(drop)]
        yield '| '+' | '.join(vals)+' |'


def report():
    start,*rows,last=list(map(json.loads,read(HERE/'triple04_02.jsonl',PIN).splitlines()))
    demand(start['event']=='START' and start['previous']==PREFIX and last['event']=='PASS','chain')
    demand(all(r['event']=='CHECKED' and r['calls']==0 for r in rows),'scope')
    table=list(summarize(rows))
    for k in ('negative','years','positive_gross','negative_deletions','count'):
        demand(last[k]==sum(r[k] for r in rows),k)
    for s in LABELS:
        group=[r for r in rows if r['study']==s]
        print(s,[sum(r[k] for r in group) for k in ['negative','positive_gross','negative_deletions']])
    return table


if __name__=='__main__':
    lines=report()
    if sys.argv[1:]==['verify']:
        page=(HERE/'TRIPLE04_AUDIT.md').read_text()
        demand([r for r in page.splitlines() if r.startswith('| 60') or r.startswith('| 50')]==lines,'table')
    print(*lines,sep='\n')
