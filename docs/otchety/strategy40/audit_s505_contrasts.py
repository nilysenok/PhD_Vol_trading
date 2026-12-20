"""Independently verify 2-way and 4-way matched S5-05 effects from aggregate fractions."""
from collections import Counter
from fractions import Fraction as Q
import json

from audit_s504_release import NAMES, PARTS, index
from audit_s505_order import demand, sign


CORE = dict(A=('A','A_O'),B=('B','B_O'),C=('C_M','C_L','C_RX','C_RY','C_DX','C_DY'))
REQUIRED = set().union(*CORE.values())
FOUR = {'C_XX','C_YY'}
LABELS = REQUIRED | FOUR | set('A_V B_V C_RX0 C_RY0 C_DX0 C_DY0 C_IN_R C_IN_D C_XM C_YM'.split())
MATRIX = ((-1,1),)
FACTORIAL = ((0,-1,0,1),(0,0,-1,1),(-1,0,0,1),(1,-1,-1,1))


def contrast(r):
    n=r['sides']
    demand(n in (2,4),'number of arms')
    columns=('means','prefix','within','contrasts','contrast','sign','fresh','exact','agreement')
    if not r['weight']:
        demand(all(r[k] is None for k in columns),'empty estimate')
        return None
    values=json.loads(r['means'])
    demand(len(values)==n and all(len(v)==3 for v in values),'effect dimensions')
    amounts=[list(map(Q,v)) for v in values]
    for k,j in [('prefix',0),('within',1)]:
        demand(json.loads(r[k])==[str(v[j]-v[j+1]) for v in amounts],k)
    result=[]
    for coefficients in MATRIX if n==2 else FACTORIAL:
        vector=[sum(a*b for a,b in zip(axis,coefficients)) for axis in zip(*amounts)]
        signs=list(map(sign,vector))
        ratios=[[str(q.numerator),str(q.denominator)] for q in vector]
        result.append(dict(ratios=ratios,signs=signs,agreement=len(set(signs))==1))
    demand(result==json.loads(r['contrasts']),'factorial effects')
    demand([r[k] for k in ('sign','fresh','exact')]==result[0]['signs'] and
           float(Q(*map(int,result[0]['ratios'][0])))==r['contrast'] and
           all(v['agreement'] for v in result) is r['agreement'],'aggregate signs')
    return r['agreement']


def coverage(row):
    name=row['book']
    label=name[2:] if name.startswith('E_') else name
    demand(label==row['label'] and (label in REQUIRED)==row['required'] and
           row['sides']==(4 if label in FOUR else 2) and
           row['combined']==name.startswith('E_'),'comparison identity')
    weight=row['weight']
    common=row['common']
    demand(0<=common<=row['cells'] and 0<=common<=weight and (weight==0)==(common==0),'weight')
    ok=True
    for i in range(4):
        for part in ('raw','matched'):
            n,d,t=[row[f'{part}{i}_{col}'] for col in ('n','dates','tickers')]
            if i>=row['sides']:
                demand(n is d is t is None,'unused arms')
                continue
            demand(0<=d<=n<=d*t and 0<=t<=min(n,17),'units')
            if part=='raw':
                bounds=(n,d,t)
                continue
            demand(all(a<=b for a,b in zip((n,d,t),bounds)) and weight<=n
                   and (n==0)==(weight==0),'unmatched units')
            ok &= d>=20 and t>=5
    demand(row['status']==('SUPPORTED' if ok else 'INSUFFICIENT'),'screen')
    return ok


def contrasts(tables):
    full={(p+k,part) for p in ('','E_') for k in LABELS for part in PARTS}
    omissions={(k,p,z) for k,p in full for z in NAMES+list(map(str,PARTS[p]))}
    keep=index(tables['support'],['book','part'],full)
    omit=index(tables['exclusions'],['book','part','excluded'],omissions)
    counts={}
    for key,rows in [('full',keep),('omit',omit)]:
        cnt=Counter()
        for r in rows.values():
            ok=coverage(r)
            agrees=contrast(r)
            cnt['supported']+=int(ok)
            cnt['required_supported']+=int(ok and r['required'])
            cnt['missing']+=int(agrees is None)
            cnt['unstable']+=int(agrees is False)
            cnt['zero']+=int(r['exact']==0)
        counts[key]=dict(cnt)
    stages=index(tables['stage'],['book','part'],
                 {(p+k,t) for p in ('','E_') for k in CORE for t in PARTS})
    for (book,part),row in stages.items():
        required=[keep[book[:-1]+k,part] for k in CORE[book[-1]]]
        available=[r for r in required if r['status']=='SUPPORTED']
        if any(r['sign']<=0 for r in available):
            outcome='REJECT'
        elif len(available)<len(required):
            outcome='INSUFFICIENT'
        elif any(not r['agreement'] for r in available):
            outcome='UNSTABLE'
        else:
            outcome='POSITIVE'
        first=required[0]
        demand(row['required']==outcome and row['eligible']==len(required) and
               row['sufficient']==len(available) and row['coverage']==first['status'] and
               all(row[k]==first[k] for k in ('sign','fresh','exact','agreement')),'stage')
    return counts
