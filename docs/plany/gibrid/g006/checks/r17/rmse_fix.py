"""Correct only independent RMSE diagnostic: mean of 17 personal roots."""
from fractions import Fraction as Q
from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
from math import isqrt
from pathlib import Path
import gzip,json
from numeric import binary
from source import HERE
from engine import label
from timeline import NAMES,blocks,evaluate_mask
from storage import write


def root_interval(x,p):
    x=Q(x)
    if x<0:raise ValueError('negative MSE')
    a,b=isqrt(x.numerator),isqrt(x.denominator)
    if a*a==x.numerator and b*b==x.denominator:return Q(a,b),Q(a,b)
    with localcontext()as c:
        c.prec=p;c.rounding=ROUND_FLOOR
        lo=c.divide(Decimal(x.numerator),Decimal(x.denominator))
        c.rounding=ROUND_CEILING
        hi=c.divide(Decimal(x.numerator),Decimal(x.denominator))
        return Q(c.next_minus(c.sqrt(lo))),Q(c.next_plus(c.sqrt(hi)))


def average_roots(values):
    if not values:raise ValueError('empty root vector')
    for p in (32,64,128,256,512):
        vv=[root_interval(x,p)for x in values]
        lo=sum((a for a,b in vv),Q(0))/len(vv)
        hi=sum((b for a,b in vv),Q(0))/len(vv)
        if float(lo)==float(hi):return dict(value=float(lo),lo=str(lo),hi=str(hi),sign=int(hi>0))
    raise ArithmeticError('uncertified mean root rounding')


def metric(rows,rule):
    groups={n:[]for n in NAMES}
    for r in rows:
        if rule in ('B','XP','T'):f=r[rule]
        else:f=r['answer'][rule[0]][{'0':0,'1':1,'E':2}[rule[-1]]]
        groups[r['ticker']].append((binary(r['Y'])-binary(f))**2)
    if any(not v for v in groups.values()):return dict(value=None,reason='empty_eval_name')
    return average_roots([sum(v,Q(0))/len(v)for v in groups.values()])


def run():
    own=HERE/'own_eval_balanced'
    if not(own/'SCORED.jsonl.gz').exists():raise PermissionError('own900 freeze required')
    old={}
    with gzip.open(own/'ledger.jsonl.gz','rt')as f:
        for line in f:
            r=json.loads(line)
            if r['kind']in ('loss','source_reference'):old[r['branch'],r['block'],r['kind'],r['rule']]=r['values']['rmse']
    result=[]
    for branch,y in [('E2016',2016),('E2018',2018)]:
        for block,c,stop in blocks(y):
            with gzip.open(HERE/'own'/f'{branch}_{block}_predictions.jsonl.gz','rt')as f:issued=[json.loads(line)for line in f]
            rows=[r for r in label(issued,stop)if evaluate_mask(r,c,stop)]
            for rule in ('S0','S1','SE','C0','C1','CE','B','XP','T'):
                kind='source_reference'if rule in ('B','XP','T')else'loss'
                answer=metric(rows,rule)
                result.append(dict(branch=branch,block=block,h=22,kind=kind,rule=rule,ticker='ALL',
                    original_sqrt_M17_MSE=old[branch,block,kind,rule],corrected_rmse=answer,
                    additional_attempts=0,full_openings=0,test2019_openings=0))
    assert len(result)==162
    write(HERE/'RMSE_FIX.jsonl.gz',result)
    print('RMSE_FIX_FROZEN162',flush=True)

if __name__=='__main__':run()
