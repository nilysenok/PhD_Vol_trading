"""Fixed per-block decisions on mature personal histories only."""
from datetime import date
from fractions import Fraction as Q
from itertools import combinations
from math import fsum
from exact import log_bounds,resolve

NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
MEM=(5,22,63)
BRK=date(2015,1,20)


def quarter(d):
    return f'{d.year}Q{(d.month-1)//3+1}'


def blocks(end):
    for year in range(2015,end):
        for m in (1,4,7,10):
            cut=date(year,m,1)
            stop=date(year,m+3,1) if m<10 else date(year+1,1,1)
            yield quarter(cut),cut,stop
    yield str(end),date(end,1,1),date(end+1,1,1)


def experts(history,name):
    levels={}
    for t,_,rv in history:
        if rv<0:
            raise ValueError('negative RV')
    for k,(t,_,rv) in enumerate(history):
        prices={}
        fb={}
        for j in MEM:
            window=history[max(0,k-j):k]
            broken=name=='IRAO' and any(d==BRK for d,_,_ in window)
            value=fsum(x for _,_,x in window)/j if len(window)==j and not broken else 0.
            reason='window'
            if value<=0:
                prev=[x for d,_,x in history[:k] if name!='IRAO' or d!=BRK]
                value=fsum(prev)/len(prev) if prev else 0.
                reason='expanding'
                if value<=0:
                    value=1e-4
                    reason='prior'
            prices[j]=value
            fb[j]=reason
        levels[t]=prices,fb
    return levels


from collections import defaultdict
from functools import lru_cache
import hashlib

POLICIES='E5 E22 E63 U A TA B TB C TC'.split()
CONTRASTS='A/U A/TA B/A B/TB C/B C/TC C/A'.split()
STATES=(-1,0,1)


def sign(x):
    return int(x>0)-int(x<0)


def trend(values):
    a,b,_,d,e=map(Q,values)
    return sign(-2*a-b+d+2*e),sign(-a+2*b-2*d+e)


def qindex(d):
    return d.year*4+(d.month-1)//3


def states(data):
    signals=defaultdict(dict)
    for name,h in data.items():
        for k in range(4,len(h)):
            day=h[k][0]
            block=h[k-4:k+1]
            if name=='IRAO' and any(d==BRK for d,_,y in block):
                continue
            signals[day][name]=trend(y for d,_,y in block)
    return signals


def peers(day,previous,name,signals):
    left=signals.get(day,{})
    right=signals.get(previous,{})
    names=sorted((left.keys() & right.keys())-{name})
    if len(names)<12:
        return None,None,names
    return (sign(sum(left[j][0] for j in names)),
            sign(sum(right[j][0] for j in names)),names)


def profiles(data):
    signals=states(data)
    frames={}
    for name,h in data.items():
        memory=experts(h,name)
        rows=[]
        last={}
        for t,k,_ in h:
            d=h[k-1][0] if k else None
            if d is not None:
                last[qindex(d)]=d
            previous=last.get(qindex(d)-1) if d else None
            x,xt=signals.get(d,{}).get(name,(None,None))
            m,mt,names=peers(d,previous,name,signals)
            e,fb=memory[t]
            reasons=[]
            if x is None:
                reasons.append('personal')
            if previous is None:
                reasons.append('previous_quarter')
            if m is None:
                reasons.append('peers')
            reasons.extend(f'fb{j}' for j in MEM if fb[j]!='window')
            rows.append(dict(ticker=name,date=t,d=d,old=previous,X=x,Xp=xt,M=m,Mp=mt,
                             donors='|'.join(names),n_donors=len(names),ok=not reasons,
                             reason='|'.join(reasons),**{f'E{j}':e[j] for j in MEM},
                             **{f'fb{j}':fb[j] for j in MEM}))
        frames[name]=rows
    return frames


def training(rows,h,cut):
    samples=[]
    for r,(v,_,y) in zip(rows,h[22:]):
        if v>=cut:
            break
        if r['ok'] and not (r['ticker']=='IRAO' and v==BRK):
            assert r['date']<v
            samples.append((r,v,Q(y)))
    return samples


def thresholds(mu,p,q):
    # For p<q the lower cost changes from p to q exactly once.
    lo,hi=boundary(p,q)
    if mu<lo:
        return False
    if mu>hi:
        return True
    p,q=Q(p),Q(q)
    return resolve(mu*(1/p-1/q),[(p/q,Q(1))])>0


@lru_cache(maxsize=100000)
def boundary(p,q):
    small,large=Q(p),Q(q)
    divisor=1/small-1/large
    return tuple(v/divisor for v in log_bounds(large/small))


@lru_cache(maxsize=50000)
def levels(a,b,c):
    first={}
    for j,x in zip(MEM,(a,b,c)):
        first.setdefault(x,j)
    return tuple(sorted(first.items()))


def pick(price,mu):
    if mu is None:
        return 22
    p,code=price[0]
    for q,next_code in price[1:]:
        if not thresholds(mu,p,q):
            break
        p,code=q,next_code
    return code


def keys(r):
    x=r['X']
    return (('U',),('A',x),('TA',r['Xp']),('B',x,r['M']),('TB',x,r['Mp']))


ALL=[('U',)]+[(s,x) for s in ('A','TA') for x in STATES]+[
    (s,x,z) for s in ('B','TB') for x in STATES for z in STATES]


def aggregates(samples):
    by=defaultdict(lambda:defaultdict(lambda:(0,Q(0))))
    for row,v,y in samples:
        for label in ('all',quarter(v)):
            group=by[label]
            for key in keys(row):
                n,total=group[key]
                group[key]=n+1,total+y
    total=by['all']
    result={'all':{key:total[key] for key in ALL}}
    for q in sorted(by):
        if q!='all':
            result[q]={key:(total[key][0]-by[q][key][0],total[key][1]-by[q][key][1]) for key in ALL}
    return result


def estimate(group):
    n,total=group['U',]
    if not n:
        return dict.fromkeys(ALL)
    u=total/n
    result={('U',):u}
    for key in ALL[1:]:
        count,y=group[key]
        if len(key)==2:
            result[key]=(y+22*u)/(count+22)
        else:
            nx,sx=group['A',key[1]]
            center=result['A',key[1]]
            result[key]=center if not sx or not count else center*(y*nx+22*sx)/((count+22)*sx)
    return result


def support(groups,params):
    result={}
    labels=[q for q in groups if q!='all']
    for x in STATES:
        for z in STATES:
            b=('B',x,z)
            if len(labels)<2 or any(groups[q]['U',][0]<22 or not groups[q][b][0]
                                    or not groups[q]['A',x][1] for q in labels):
                continue
            vals=[params[q][b] for q in labels]
            # At fixed prices the selected level is monotone in mu.
            result[x,z]=(min(vals),max(vals))
    return result


def core(row,params,eligible,active,calibration=False):
    default={f'E{j}':j for j in MEM}
    if not row['ok'] or not active:
        return {**default,**dict.fromkeys(POLICIES[3:],22)},False,False,False
    price=levels(*(row[f'E{j}'] for j in MEM))
    codes={**default,**{a[0]:pick(price,params[a]) for a in keys(row)
                        if not calibration or a[0] in ('A','B')}}
    support_key=row['X'],row['M']
    available=support_key in eligible
    candidate=available and codes['A']!=codes['B']
    stable=candidate and all(pick(price,u)==codes['B'] for u in eligible[support_key])
    return codes,available,candidate,stable


def hash_key(name,t):
    b=f'R13|{name}|{t.isoformat()}'.encode('ascii')
    return int.from_bytes(hashlib.sha256(b).digest(),'big')


def mask(n,k,H):
    assert 0<=k<=n and 0<=H<2**256
    return n*H<k*2**256


def apply(row,params,eligible,active,n,k):
    codes,sup,candidate,stable=core(row,params,eligible,active)
    H=hash_key(row['ticker'],row['date'])
    passed=mask(n,k,H)
    kept=bool(stable and n)
    control=candidate and passed
    codes['C']=codes['B'] if kept else codes['A']
    codes['TC']=codes['B'] if control else codes['A']
    return dict(**codes,N=n,k=k,H=H,supported=int(sup),candidate=int(candidate),
                stable=int(stable),kept=int(kept),mask=int(passed),control=int(control))


def fit(samples):
    groups=aggregates(samples)
    params={label:estimate(group) for label,group in groups.items()}
    eligible=support(groups,params)
    calibration=[]
    n=k=0
    active=len(samples)>=22
    for row,v,_ in samples:
        codes,sup,candidate,stable=core(row,params['all'],eligible,active,True)
        n+=int(candidate)
        k+=int(stable)
        calibration.append(dict(date=row['date'],tp=v,A=codes['A'],B=codes['B'],
                                supported=int(sup),candidate=int(candidate),stable=int(stable)))
    return groups,params,eligible,calibration,n,k
