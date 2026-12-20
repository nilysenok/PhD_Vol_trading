"""Conservation on entry and financial clocks, family signs, aggregate disclosures only."""
from decimal import Decimal as D
from fractions import Fraction
from itertools import product
import sys
import json
from aggregate import load,group,S5,FIX,MAIN,digest,read

# The label identifies an experiment on filled controls. Candidate/control are full books.
TRIALS={
    'T':('T','Q'),'A':('A','AT'),'B':('B','BI'),'B_N':('B','BN'),
    'B_acc':('B','BA'),'C':('C','CX'),'C_L':('C','CL'),'C_H':('C','CH'),
    'A_T':('A','T'),'B_T':('B','T'),'C_T':('C','T'),
    'A_B':('A','B'),'A_C':('A','C'),'B_C':('B','C')}
PARTS=('R1','R2')
YEARS=tuple(map(str,range(2015,2022)))
SCALE=10**12
LIMIT=D('2e-12')


def family(t,count):
    assert count in (128,16)
    groups=range(7) if count==128 else [0,0,1,1,2,2,3]
    s=group(t['slices'],'book group label')
    dates=[s['A','year',j]['dates'] for j in YEARS]
    assert all([s[k,'year',j]['dates'] for j in YEARS]==dates for k, in group(t['scores'],'book'))
    def amount(a,b,y):
        return round(SCALE*(s[a,'year',y]['net']-s[b,'year',y]['net']))
    flow=[[amount(a,b,y) for y in YEARS] for a,b in MAIN.items()]
    def value(row):
        return min(Fraction(sum(row[:4]),sum(dates[:4])),Fraction(sum(row[4:]),sum(dates[4:])))
    observed=[value(row) for row in flow]
    counters=[[0,0] for _ in MAIN]
    for mask in product([-1,1],repeat=max(groups)+1):
        outcomes=[value([x*mask[i] for x,i in zip(row,groups)]) for row in flow]
        for j,q in enumerate(observed):
            counters[j][0]+=int(outcomes[j]>=q)
            counters[j][1]+=int(max(outcomes)>=q)
    trials=group(t['search'],'book masks')
    for j,k in enumerate(MAIN):
        v=trials[k,count]
        assert counters[j]==[v['n'],v['nmax']]
        assert float(observed[j]/SCALE)==float(v['observed'])
    return counters


def partition(t):
    diff=group(t['differences'],'a b part')
    output={}
    for prefix,label,part in product(('','E_'),TRIALS,PARTS):
        a,b=[prefix+k for k in TRIALS[label]]
        which='right_net' if label in ('A_B','A_C','B_C') else 'base_net'
        flow=[x for x in t['funnel'] if (x['book'],x['part'])==(prefix+label,part)]
        terms=dict(chosen=D(0),rejected=D(0),access=D(0),occupancy=D(0),other=D(0))
        for item in flow:
            why=item['reason']
            field='other'
            if why in ('ACCEPT','EXCLUDE'):
                field='chosen' if why=='ACCEPT' else 'rejected'
            elif why.startswith('PRIOR_'):
                field='occupancy'
            elif why in ('PANEL','NO_SWING','NO_CH','GRID_EDGE','SPREAD_EDGE'):
                field='access'
            terms[field]+=item['left_net']-item[which]
        delta=diff[a,b,part]
        orders=[q for q in t['moves'] if (q['a'],q['b'],q['part'])==(a,b,part)]
        assert abs(sum(terms.values())-sum(q['net'] for q in orders if not q['night']))<=LIMIT
        terms['evening']=sum((q['net'] for q in orders if q['night']),D(0))
        assert abs(sum(terms.values())-delta['entry_net'])<=LIMIT
        terms['calendar']=-delta['transfer']
        assert abs(sum(terms.values())-delta['net'])<=LIMIT
        assert abs(sum(terms.values())-delta['rf']-delta['xs'])<=LIMIT
        output[a,b,part]=terms
    assert len(output)==56
    for prefix,k,part in product(('','E_'),MAIN,PARTS):
        a,b,q=prefix+k,prefix+'T',prefix+'Q'
        # No conditional contrast to Q: first account for T then conditionally analyse shape.
        assert abs(sum(output[a,b,part].values())+sum(output[b,q,part].values())-diff[a,q,part]['net'])<=LIMIT
        if not prefix:
            continue
        direct=diff[k,'Q',part]['net']+next(
            x['net'] for x in t['clock'] if (x['book'],x['part'])==('Q',part))
        assert abs(diff[a,'E_REF',part]['net']-direct)<=LIMIT
    return output


def review(t):
    counters={n:family(t,n) for n in (128,16)}
    blocks=partition(t)
    return dict(counts=counters,checkpoints=len(blocks),trading_calls=0)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    arg,=sys.argv[1:]
    if arg=='fixtures':
        for name,pin in FIX.items():
            print(name,review(load(name,pin)))
    else:
        import re
        assert re.fullmatch('[a-f0-9]{64}',arg)
        log=S5/'audit04'/'review01.jsonl'
        first,end=map(json.loads,read(log,arg).splitlines())
        assert end['event']=='SUCCESS' and first['event']=='START' and first['calls']==end['calls']==0
        print(review(load('R',first['sha'])))
