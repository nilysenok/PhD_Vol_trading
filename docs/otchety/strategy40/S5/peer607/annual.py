"""100 simultaneous yearly and two-year contrasts for the S6-07 dictionary."""
from fractions import Fraction as Q
import math
from .ledger import ACTIVE,YEARS,AXES,REQUIRED,product_lines,numeric,bit

KEYS=tuple(product_lines(REQUIRED,AXES))
assert len(set(KEYS))==len(KEYS)==100


def quantize(raw):
    x=float(numeric(raw))
    assert math.isfinite(x)
    return round(Q(x)*10**12)


def collect(index):
    values={}
    passive=0
    for key in KEYS:
        v=[]
        for year in YEARS:
            r=index[(*key,'Y',year)]
            active=year in ACTIVE[key[2]]
            assert bit(r['active'])==active
            if not active:
                passive+=1
                assert not r['effect'] or numeric(r['effect'])==0
                v.append(0)
            else:
                v.append(quantize(r['effect']))
        values[key]=tuple(v)
    assert passive==350
    return values


def name(key):
    a,b,p,k=key
    return f'S6-07:{a}~{b}:{p}:{k}'


def score(terms,grid):
    assert grid in ('B4','B7') and len(terms)==7 and all(type(v) is int for v in terms)
    blocks=terms if grid=='B7' else [sum(terms[i:i+2]) for i in range(0,7,2)]
    den=sum(x*x for x in blocks)
    signed=[]
    for mask in range(1<<len(blocks)):
        value=sum(-z if mask>>i&1 else z for i,z in enumerate(blocks))
        # Signed squares preserve the order of the studentized statistic including zero.
        signed.append((value,Q(value*abs(value),den) if den else Q()))
    return den,signed


def joint(values,grid):
    assert set(values)==set(KEYS)
    order=sorted(KEYS,key=name)
    entries={}
    for k in order:
        assert all(not x for x,y in zip(values[k],YEARS) if y not in ACTIVE[k[2]])
        entries[k]=score(values[k],grid)
    size=128 if grid=='B7' else 16
    top=[]
    for i in range(size):
        leader=max(order,key=lambda k:entries[k][1][i][1])
        top.append((name(leader),entries[leader][1][i][1]))
    counts={}
    for k in order:
        _,series=entries[k]
        threshold=series[0][1]
        own=sum(y>=threshold for _,y in series)
        upper=sum(y>=threshold for _,y in top)
        active=len(ACTIVE[k[2]]) if grid=='B7' else 2
        step=size//(2**active)
        assert own%step==0 and step<=own<=upper<=size
        counts[k]=(own,upper)
    peak=0
    for i,k in enumerate(sorted(order,key=lambda x:counts[x][0])):
        n,nmax=counts[k]
        peak=min(size,max(peak,(len(order)-i)*n))
        counts[k]=(n,nmax,peak)
        assert peak==size
    return entries,top,counts


def sensitivity(left,right,w,estimate,sign):
    assert type(w) is int and w>=0
    a,b=Q(left),Q(right)
    assert (str(a),str(b))==(left,right)
    if not w:
        assert not a and not b and estimate==sign==''
        return None
    d=(a-b)*10000/w
    assert sign in ('1','-1','0','1.0','-1.0','0.0')
    assert numeric(sign)==(d>0)-(d<0)
    observed=float(numeric(estimate))
    assert math.isfinite(observed) and observed==float(d)
    return d
