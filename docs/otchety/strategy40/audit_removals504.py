"""Explain the effect of one combined trade ranking using signed S5-04 totals only."""
from collections import Counter
from math import fsum

from audit_s504_release import HOME, demand, index, lines, read, table
from audit_s504_study import BOOKS

PIN = '15c8fb009ee89019dcc5ea14209c516deb89de6f24b0d1bcb5b9b6ca6f632124'
PERCENT = (1,5,10)
ARMS = BOOKS[2:14]


def load():
    root = HOME/'published504_R_01'
    start,end = lines(read(root.with_suffix('.jsonl'),PIN))
    demand(start['scope']['mode']=='R' and start['scope']['N']==20796 and end['event']=='SUCCESS'
           and start['calls']==end['calls']==0,'scope')
    return {k:table(root,k,end['files'][k])[0] for k in ('tail','clock','scores','composition')}


def audit(tables):
    scores = index(tables['scores'], ['book'], {(k,) for k in BOOKS})
    times = index(tables['clock'], ['book','part'], {(k,r) for k in BOOKS for r in ('R1','R2')})
    tails = index(tables['tail'], ['book','top'], {(k,p) for k in BOOKS for p in PERCENT})
    errors = []

    def equal(a,b):
        err = abs(a-b)
        demand(err<=2e-12,'cash mismatch')
        errors.append(err)

    def total(k,field):
        return fsum(times[k,r][field] for r in ('R1','R2'))

    for (k,p),row in tails.items():
        score = scores[k,]
        n = score['trades']
        demand(row['n']==min(n,max(1,round(n*p/100))) and total(k,'n')==n,'removal count')
        equal(row['left']+row['removed'],total(k,'net'))
        if p==5:
            demand(total(k,'removed')==total(k,'deducted')==row['n']==score['removed'],'5% count')
            equal(row['removed'],total(k,'entry_out'))
            equal(row['removed'],total(k,'financial_out'))
            equal(row['left'],total(k,'k'))
            equal(row['left'],total(k,'reduced'))
    groups = tables['composition']
    demand({r['book'] for r in groups}<=set(ARMS),'composition coverage')
    for row in groups:
        demand(row['combined']==row['alone'],'changed status')
        equal(row['net'],0.)
    out = {}
    for k in ARMS:
        b = 'E_'+k
        for period in ('R1','R2'):
            day,night,combined = (times[tag,period] for tag in (k,'E_REF',b))
            for flag,leg in ((False,day),(True,night)):
                filled = sum(q['n'] for q in groups if q['book']==k and q['part']==period
                             and q['night'] is flag and q['combined'] in ('CLOSED','LATE_EXIT'))
                demand(filled==leg['n'],'component fills')
            for field in ('net','n','fee'):
                equal(day[field]+night[field],combined[field])
        for p in PERCENT:
            day,night,combined = (tails[tag,p] for tag in (k,'E_REF',b))
            # Compare the same full period, keeping one common evening control.
            removed = fsum([combined['removed'],-day['removed'],-night['removed']])
            remaining = fsum([combined['left'],-day['left'],-night['left']])
            equal(removed,-remaining)
            out[k,p] = dict(day=day['n'],night=night['n'],both=combined['n'],
                            count_delta=combined['n']-day['n']-night['n'],
                            removed_pp=100*removed,remaining_pp=100*remaining)
    return out, len(errors),max(errors)


if __name__=='__main__':
    out,n,err = audit(load())
    print(n,err)
    for p in PERCENT:
        rows = [out[k,p] for k in ARMS]
        excess = [r['removed_pp'] for r in rows]
        print(p,Counter(r['count_delta'] for r in rows),min(excess),max(excess))
        for k in 'ABC':
            print(k,p,out[k,p])
