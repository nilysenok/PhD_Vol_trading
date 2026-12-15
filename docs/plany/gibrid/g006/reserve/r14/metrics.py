"""M17 and controls on already frozen levels. Intervals use units of 10^-48."""
from fractions import Fraction as Q
from functools import lru_cache
from collections import defaultdict
from itertools import groupby
from math import floor,ceil

from exact import resolve, log_bounds
from core import RULES as POLICIES,CONTRASTS,quarter,BASE,finite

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


def audit(rows,names,proofs):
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
    squares={};absolute={};pre={}
    for rule in POLICIES:
        a,b,c=[total(row[p][1] for row in detail[rule].values()) for p in range(3)]
        gap=minus(a,add(b,c))
        assert gap[0]<=0<=gap[1]
        rr=rule.lstrip('L')
        diff=[Q(row[-1][rule])-Q(row[3]) for row in rows]
        squares[rule]=[w*z*z for w,z in zip(weights,diff)]
        absolute[rule]=[w*abs(z) for w,z in zip(weights,diff)]
        if rr not in pre and rr in BASE:
            pre[rr]=[w*(Q(row[-1]['mu'][rr])-Q(row[3]))**2 for row,w in zip(rows,weights)]
        scores[rule]=dict(m17=number(a),day=number(b),within=number(c),mse=float(sum(squares[rule])),
            mae=float(sum(absolute[rule])),mse_mu=float(sum(pre[rr])) if rr in BASE else None,status='observed')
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
        # Quarter level weights shared across all queries of a name.
        kk=pair[-1] if left.endswith('H') else left[-1]
        ok=[];eqcode=[]
        for k,r in enumerate(rows):
            flags=r[-1]['codes']
            ok.append(changed[k] and flags['active'] and flags['vz'+kk] and
                      ('T' not in right or flags['vt'+kk]))
            eqcode.append(flags[left.lstrip('L')]==flags[right.lstrip('L')])
        def stats(i,ix,j):
            extra={}
            for key,table in [('mse',squares),('mae',absolute),('mse_mu',pre)]:
                rv=table[right.lstrip('L') if key=='mse_mu' else right]
                lv=table[left.lstrip('L') if key=='mse_mu' else left]
                val=sum(rv[k]-lv[k] for k in ix)
                extra[key]=strict_float(val)
            m,day,within=[metric_difference([col[k] for k in ix],proofs,pair+' '+i+' '+label)
                         for col,label in zip(terms,['m17','day','within'])]
            selected=[k for k in ix if changed[k]]
            eligible=[k for k in ix if ok[k]]
            gain=sum(max(0.,signed[k]) for k in ix)
            harm=sum(max(0.,-signed[k]) for k in ix)
            assert abs(m-(gain-harm))<=1e-12+abs(m)*1e-12
            base=[terms[0][k] for k in ix]
            price=metric_difference(base,proofs,pair+' '+i+' P',j)
            eligible_gain=metric_difference([terms[0][k] for k in eligible],proofs,pair+' '+i+' eligible') if eligible else 0.
            assert abs(price+float(j)-m)<1e-12+abs(m)*1e-12
            if not j:proofs.append(dict(label=pair+' '+i+' J',proof='rational_zero'))
            return dict(m17=m,day=day,within=within,D=m,J=strict_float(j),P=price,gain=gain,harm=harm,
                        changed_rows=len(selected),row_fraction=len(selected)/len(ix),
                        codes_changed=sum(not eqcode[k] for k in ix),
                        mass=float(sum(weights[k] for k in selected)),
                        changed=len(set(rows[k][0] for k in selected)),
                        eligible_gain=eligible_gain,eligible_rows=len(eligible),
                        eligible_names=len(set(rows[k][0] for k in eligible)),
                        **extra)
        def cov(ix):
            seq=[]
            for k in ix:
                _,t,_,y,values=rows[k]
                if not changed[k]:
                    diff=Q(0)
                else:
                    diff=1/Q(values[right])-1/Q(values[left])
                seq.append((t,Q(y),diff))
            return decompose(seq,Q(0))[0]
        parts=[]
        for i,ix in grouped.items():
            weighted_j=cov(ix)*w[i]
            parts.append(weighted_j)
            per_name[pair,i]=stats(i,ix,weighted_j)
        entry=stats('all',range(len(rows)),batched(parts))
        entry['name_fraction']=entry['changed']/len(names)
        entry['wins']=sum(bool(per_name[pair,i]['eligible_rows'] and per_name[pair,i]['m17']>0) for i in names)
        contributions=[];peak=None
        for v,ids in sorted(dates.items()):
            items=[terms[0][k] for k in ids]
            val=metric_difference(items,proofs,pair+' '+v.isoformat())
            by_date.append(dict(rule=pair,tp=v,gain=val))
            contributions.append(val)
            sgn=1 if val>=0 else -1
            if peak is None:
                peak=v,sgn,items
            else:
                cmp=abs_diff(items,sgn,peak[2],peak[1],proofs,pair+' '+v.isoformat()+' absolute')
                if cmp>0:peak=v,sgn,items
        mass=sum(map(abs,contributions))
        entry['concentration']=max(map(abs,contributions))/mass if mass else None
        entry['largest_tp']=peak[0]
        entry['without_largest']=metric_difference([item for r,item in zip(rows,terms[0]) if r[2]!=peak[0]],
                                                     proofs,pair+' no largest')
        for side,positive in (('up',True),('down',False)):
            ids=[j for j in range(len(rows)) if changed[j] and (rows[j][-1][left]>rows[j][-1][right])==positive]
            entry[side]=len(ids)
            entry[side+'_losses']=sum(signed[j]<0 for j in ids)
            entry[side+'_ties']=sum(signed[j]==0 for j in ids)
            entry[side+'_harm']=sum(max(-signed[j],0.) for j in ids)
            entry[side+'_gain']=sum(max(signed[j],0.) for j in ids)
        assert abs(entry['m17']-sum(contributions))<=1e-12+abs(entry['m17'])*1e-12
        assert abs(entry['m17']-sum(per_name[pair,i]['m17'] for i in names))<=1e-12+abs(entry['m17'])*1e-12
        assert abs(entry['m17']-entry['day']-entry['within'])<=1e-12+abs(entry['m17'])*1e-12
        scores[pair]=entry
    return scores,per_name,by_date

def strict_float(q):
    v=finite(q)
    if q and not v:raise ArithmeticError('nonzero rational rounded to zero')
    return v

def abs_diff(curr,sc,prev,sp,proofs,label):
    def orient(items,s):
        for w,a,b,j in items:
            if a!=b:yield (w,a,b,j) if s>0 else (w,b,a,(-j[1],-j[0]))
    items=list(orient(curr,sc))+list(orient(prev,-sp))
    return metric_difference(items,proofs,label) if items else 0.

def cmp_status(r,outer,represented=True):
    if not represented or not r or not r['eligible_rows']:return 'unavailable'
    if outer and r['eligible_names']<9:return 'insufficient_support'
    if any(r[key]<=0 for key in ('m17','J','mse_mu','eligible_gain')):return 'fail'
    if outer and (r['within']<=0 or r['wins']<9):return 'fail'
    return 'pass'

def combined(labels):
    return next(z for z in ('unavailable','insufficient_support','fail','pass') if z in labels)

def decide(tags,scores,raw):
    ext='Q' not in tags['block']
    states={label:{r[-1]['codes'][label] for r in raw if r[-1]['codes']['active']} for label in ('z2','t2')}
    records=[]
    for j,k in enumerate('123'):
        labels=[]
        for pair in CONTRASTS[6*j:6*j+6]:
            rep=k!='2' or all(v=={0,1} for v in states.values())
            r=scores[0][pair] if scores else {}
            status=cmp_status(r,ext,rep)
            if not pair.startswith('L'):labels.append(status)
            if scores:
                r['status']=status if not pair.startswith('L') else 'diagnostic'
                r['represented']=int(rep)
        records.append(dict(**tags,mechanism='ABC'[j],status=combined(labels),represented_z2=len(states['z2']),
                            represented_t2=len(states['t2']),c1=labels[0],c2=labels[1],c3=labels[2]))
    return records

def decide_branch(states,outer,threshold):
    avail=sum(s in ('pass','fail') for s in states)
    wins=states.count('pass')
    if outer=='unavailable':return 'unavailable'
    if outer=='insufficient_support' or avail<threshold:return 'insufficient_support'
    if outer=='fail' or wins<threshold:return 'fail'
    return 'pass'

def conclude(decisions):
    out=[]
    for mech in 'ABC':
        results=[]
        for branch,threshold in (('E2016',3),('E2018',9)):
            sub={r['block']:r['status'] for r in decisions if r['branch']==branch and r['mechanism']==mech}
            outer=sub.pop(branch[1:])
            vals=list(sub.values())
            assert len(vals)==4*threshold//3
            status=decide_branch(vals,outer,threshold)
            results.append(status)
            out.append(dict(branch=branch,mechanism=mech,outer=outer,
                            available=sum(s in ('pass','fail') for s in vals),wins=vals.count('pass'),status=status))
        out.append(dict(branch='ALL',mechanism=mech,status=combined(results)))
    return out
