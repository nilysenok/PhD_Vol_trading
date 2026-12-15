"""M17 and controls on already frozen levels. Intervals use units of 10^-48."""
from fractions import Fraction as Q
from functools import lru_cache
from collections import defaultdict
from itertools import groupby
from math import floor,ceil

from exact import components, resolve, log_bounds
from selection import MEM, B,I,POLICIES,CONTRASTS,quarter

UNIT=10**48
ZERO=(0,0)


@lru_cache(maxsize=200000)
def loss(x):
    a,b=log_bounds(x)
    return floor(max(0,x-1-b)*UNIT),ceil((x-1-a)*UNIT)


def scaled(pair,w):
    if w<0:
        return floor(w*pair[1]),ceil(w*pair[0])
    return floor(w*pair[0]),ceil(w*pair[1])


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def minus(a,b):
    return a[0]-b[1],a[1]-b[0]


def number(pair):
    return (pair[0]+pair[1])/(2*UNIT)


def measure(pair,expression,proofs,label):
    if pair[0]>0 or pair[1]<0:
        return number(pair)
    q,terms=expression()
    sign=resolve(q,terms,proofs,label)
    if not sign:
        return 0.
    # An interval containing zero with a proved nonzero value must not be rounded to zero.
    for prec in (96,192,384,768,1536):
        lo=hi=q
        for p,c in terms:
            a,b=log_bounds(p,prec)
            lo+=c*(a if c>0 else b)
            hi+=c*(b if c>0 else a)
        if lo>0 or hi<0:
            x=float((lo+hi)/2)
            assert x*sign>0
            return x
    raise ArithmeticError('unresolved '+label)


def mixtures(alpha):
    data={j:{j:Q(1)} for j in POLICIES}
    data['Bbar']={l:Q(1,16) for l in B}
    data['Ibar']={l:Q(1,16) for l in I}
    data['R']={l:w for l,w in [('A',alpha),('U',1-alpha)] if w}
    return data


def part(values,p):
    return (values[0],values[1],values[2])[p]


def evaluate(rows,names,codes,alpha,proofs):
    """rows is a list of (name,t,v,Y,E). Group v may be incomplete."""
    names=list(names)
    grouped={i:[] for i in names}
    dates=defaultdict(list)
    for i,t,v,y,e in rows:
        grouped[i].append((t,v,y,e))
        dates[v].append(i)
    if not all(grouped.values()):
        return None
    weights={i:Q(1,len(names)*len(grouped[i])) for i in names}
    models=mixtures(alpha)
    z={}
    factors={}
    for i in names:
        for t,v,y,e in grouped[i]:
            for j in MEM:
                z[i,v,j]=Q(y)/Q(e[j])
        # Exact personal K and J with within-quarter normalization.
        parts=defaultdict(Q)
        for q,grp in groupby(sorted(grouped[i]),key=lambda row:quarter(row[0])):
            pairs=[(y,e) for _,_,y,e in grp]
            for l,sign in [('U',1),('A',-1)]:
                u,k,j=components(pairs,codes[i][l])
                weight=sign*len(pairs)*weights[i]
                parts['K']+=weight*k
                parts['J']+=weight*j
                parts['U']+=weight*u.q
                parts['Ulevel']+=weight*(u.q+k-j)
                parts['all']+=weight*(u.q+k)
        assert parts['K']+parts['U']==parts['all']==parts['J']+parts['Ulevel']
        factors[i]=parts
    exact_k=sum(factors[i]['K'] for i in names)
    exact_j=sum(factors[i]['J'] for i in names)
    mean={}
    cache={}
    detail={}
    for v,ids in dates.items():
        mass=sum(weights[i] for i in ids)
        day_cache={}
        for rule in POLICIES:
            ratio=tuple(z[i,v,codes[i][rule]] for i in ids)
            if ratio not in day_cache:
                day_cache[ratio]=sum(weights[i]*x for i,x in zip(ids,ratio))/mass
            center=mean[v,rule]=day_cache[ratio]
            for i,x in zip(ids,ratio):
                key=weights[i],x,center
                if key not in cache:
                    cache[key]=tuple(scaled(loss(r),weights[i]) for r in (x,center,x/center))
                detail[i,v,rule]=cache[key]

    def terms(i,v,rule,p):
        x=z[i,v,codes[i][rule]]
        center=mean[v,rule]
        return (x,center,x/center)[p]

    def signed_sum(idx,coeff,p,label):
        filtered=[(i,v,rule,w) for i,v in idx for rule,w in coeff.items() if w]
        pair=ZERO
        for i,v,rule,w in filtered:
            pair=add(pair,scaled(detail[i,v,rule][p],w))

        def symbolic():
            sums=defaultdict(Q)
            for i,v,rule,w in filtered:
                sums[terms(i,v,rule,p)]+=weights[i]*w
            rational=Q(0)
            logs=[]
            for x,w in sums.items():
                if w and x!=1:
                    rational+=w*(x-1)
                    logs.append((x,-w))
            return rational,logs
        return measure(pair,symbolic,proofs,label)

    # Sum per-policy intervals once, no level averaging of controls.
    raw={}
    for name in names:
        for rule in POLICIES:
            triples=[detail[name,v,rule] for t,v,y,e in grouped[name]]
            raw[name,rule]=[tuple(map(sum,zip(*col))) for col in zip(*triples)]
    for rule in POLICIES:
        raw['',rule]=[tuple(map(sum,zip(*col))) for col in zip(*(raw[i,rule] for i in names))]
    def score(i,coeff,p):
        ans=ZERO
        for l,w in coeff.items():
            ans=add(ans,scaled(raw[i,l][p],w))
        return ans
    def met(i,rule):
        coeff=models[rule]
        m=number(score(i,coeff,0))
        if rule=='R':
            return dict(m17=m,day=None,within=None)
        day,inside=score(i,coeff,1),score(i,coeff,2)
        if not i:
            check=minus(score(i,coeff,0),add(day,inside))
            assert check[0]<=0<=check[1]
        return dict(m17=m,day=number(day),within=number(inside))

    totals={l:met('',l) for l in models}
    namescores={}
    daily=[]
    for rule in CONTRASTS:
        left,right=rule.split('/')
        coeff=models[right].copy()
        coeff[left]=coeff.get(left,0)-1
        changed={}
        for i in names:
            changed[i]=any(e[codes[i][left]]!=e[codes[i][r]]
                           for t,v,y,e in grouped[i] for r in models[right])
        for i in ['']+names:
            rec=dict(changed=sum(changed.values()) if not i else int(changed[i]))
            for p,k in enumerate(['m17','day','within']):
                if p and right=='R':
                    rec[k]=None
                    continue
                pair=score(i,coeff,p)
                if pair[0]<=0<=pair[1]:
                    idx=[(name,v) for name in ([i] if i else names) for _,v,_,_ in grouped[name]]
                    rec[k]=signed_sum(idx,coeff,p,f'{rule} {i} {k}')
                else:
                    rec[k]=number(pair)
            if rule=='A/U':
                k,j=(factors[i]['K'],factors[i]['J']) if i else (exact_k,exact_j)
                rec.update(K=float(k),J=float(j),K_minus_J=float(k-j))
            if i:
                namescores[rule,i]=rec
            else:
                totals[rule]=rec
        gains=[]
        for v,ids in sorted(dates.items()):
            val=signed_sum([(i,v) for i in ids],coeff,0,f'{rule} {v.isoformat()}')
            daily.append(dict(rule=rule,tp=v,gain=val))
            gains.append(abs(val))
        totals[rule]['concentration']=max(gains)/sum(gains) if sum(gains) else None
        assert abs(sum(namescores[rule,i]['m17'] for i in names)-totals[rule]['m17'])<1e-12
        assert abs(sum(r['gain'] for r in daily if r['rule']==rule)-totals[rule]['m17'])<1e-12
    expected=sum((int(codes[i]['C']!=codes[i]['U'])-float(alpha))*namescores['A/U',i]['m17'] for i in names)
    assert abs(expected-totals['C/R']['m17'])<1e-12
    return totals,namescores,daily
