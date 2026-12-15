"""M17 and controls on already frozen levels. Intervals use units of 10^-48."""
from fractions import Fraction as Q
from functools import lru_cache
from collections import defaultdict
from itertools import groupby
from math import floor,ceil

from exact import resolve, log_bounds
from selection import MEM, POLICIES,CONTRASTS,quarter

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


def batched(values):
    data=list(values)
    while len(data)>1:
        data=[sum(data[k:k+2]) for k in range(0,len(data),2)]
    return data[0] if data else Q(0)


def total(items):
    left=right=0
    for a,b in items:
        left+=a
        right+=b
    return left,right


def metric_difference(items,proofs,label,offset=Q(0)):
    """Terms are (weight, control ratio, proposed ratio, interval)."""
    def expr():
        coeff=defaultdict(Q)
        for w,a,b,_ in items:
            if a!=b:
                coeff[a]+=w
                coeff[b]-=w
        numer=batched(w*(x-1) for x,w in coeff.items() if w)
        return numer-offset,[(x,-w) for x,w in coeff.items() if w]
    return measure(minus(total(v[-1] for v in items),(floor(offset*UNIT),ceil(offset*UNIT))),expr,proofs,label)


def decompose(seq,origin):
    """Quarter-weighted Cov(Y,a) and economic residual, in exact arithmetic."""
    jparts=[]
    dev=[]
    for _,qrows in groupby(sorted(seq,key=lambda z:z[0]),key=lambda row:quarter(row[0])):
        vals=list(qrows)
        a=batched(z[2] for z in vals)
        y=sum(z[1] for z in vals)
        ya=batched(z[1]*z[2] for z in vals)
        jparts.append(ya-y*a/len(vals))
        if origin is None:
            assert not a and not ya
        else:
            dev.append(ya-origin*a)
    return batched(jparts),batched(dev)


def audit(rows,names,means,proofs):
    """Each scored row carries only frozen levels, name, t, v and Y."""
    names=list(names)
    grouped={i:[] for i in names}
    dates=defaultdict(list)
    for k,(i,t,v,y,levels) in enumerate(rows):
        grouped[i].append(k)
        dates[v].append(k)
    if not all(grouped.values()):
        return None
    w={i:Q(1,len(names)*len(grouped[i])) for i in names}
    weights=[w[i] for i,*_ in rows]
    ratios=[]
    for i,t,v,y,prices in rows:
        cache={p:Q(y)/Q(p) for p in set(prices[r] for r in POLICIES)}
        ratios.append({r:cache[p] for r,p in prices.items() if r in POLICIES})
    detail=defaultdict(dict)
    for v,ids in dates.items():
        mass=sum(weights[k] for k in ids)
        day_cache={}
        cost_cache={}
        for rule in POLICIES:
            ratio=tuple(ratios[k][rule] for k in ids)
            if ratio not in day_cache:
                day_cache[ratio]=sum(weights[k]*x for k,x in zip(ids,ratio))/mass
            center=day_cache[ratio]
            for k,x in zip(ids,ratio):
                key=weights[k],x,center
                if key not in cost_cache:
                    cost_cache[key]=tuple((r,scaled(loss(r),weights[k])) for r in (x,center,x/center))
                detail[rule][k]=cost_cache[key]
    scores={}
    for rule in POLICIES:
        a,b,c=[total(row[p][1] for row in detail[rule].values()) for p in range(3)]
        gap=minus(a,add(b,c))
        assert gap[0]<=0<=gap[1]
        scores[rule]=dict(m17=number(a),day=number(b),within=number(c))
    per_name={}
    by_date=[]
    for pair in CONTRASTS:
        left,right=pair.split('/')
        terms=[[],[],[]]
        signed=[]
        changed=[]
        for k,r in enumerate(rows):
            for p in range(3):
                x,a=detail[right][k][p]
                y,b=detail[left][k][p]
                part=ZERO if x==y else minus(a,b)
                terms[p].append((weights[k],x,y,part))
            changed.append(r[-1][left]!=r[-1][right])
            signed.append(metric_difference([terms[0][k]],proofs,pair+' row '+str(k))
                          if changed[-1] else 0.)
        jparts=[]
        dparts=[]
        def stats(i,ix,j,residual):
            vals=[metric_difference([col[k] for k in ix],proofs,pair+' '+i+' '+label)
                  for col,label in zip(terms,['m17','day','within'])]
            m,day,within=vals
            selected=[k for k in ix if changed[k]]
            gain=sum(max(0.,signed[k]) for k in ix)
            harm=sum(max(0.,-signed[k]) for k in ix)
            assert abs(m-(gain-harm))<=1e-12
            base=[terms[0][k] for k in ix]
            price=metric_difference(base,proofs,pair+' '+i+' P',j)
            level=metric_difference(base,proofs,pair+' '+i+' D0',residual)
            assert abs(price+float(j)-m)<1e-12 and abs(level+float(residual)-m)<1e-12
            return dict(m17=m,day=day,within=within,D=m,J=float(j),P=price,
                        residual=float(residual),D0=level,gain=gain,harm=harm,
                        changed_rows=len(selected),row_fraction=len(selected)/len(ix),
                        mass=float(sum(weights[k] for k in selected)),
                        changed=len(set(rows[k][0] for k in selected)))
        for i,ix in grouped.items():
            seq=[]
            for k in ix:
                _,t,_,y,values=rows[k]
                seq.append((t,Q(y),1/Q(values[right])-1/Q(values[left])))
            j,dev=decompose(seq,means[i])
            jparts.append(j*w[i]);dparts.append(dev*w[i])
            per_name[pair,i]=stats(i,ix,jparts[-1],dparts[-1])
        entry=stats('all',range(len(rows)),batched(jparts),batched(dparts))
        entry['name_fraction']=entry['changed']/len(names)
        if pair=='C/TC':
            chosen=[k for k,row in enumerate(rows) if row[-1]['nondegenerate']]
            entry['nondegenerate_gain']=metric_difference([terms[0][k] for k in chosen],
                                                         proofs,pair+' nondegenerate')
        contributions=[]
        for v,ids in sorted(dates.items()):
            val=metric_difference([terms[0][k] for k in ids],proofs,pair+' '+v.isoformat())
            by_date.append(dict(rule=pair,tp=v,gain=val))
            contributions.append(val)
        mass=sum(map(abs,contributions))
        entry['concentration']=max(map(abs,contributions))/mass if mass else None
        assert abs(entry['m17']-sum(contributions))<=1e-12
        assert abs(entry['m17']-sum(per_name[pair,i]['m17'] for i in names))<=1e-12
        assert abs(entry['m17']-entry['day']-entry['within'])<=1e-12
        scores[pair]=entry
    return scores,per_name,by_date
