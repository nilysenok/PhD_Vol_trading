"""Synthetic-stage R10B aggregation of certified losses, with exact dyadic sums.

Return (bounds, witness). Bounds are six continuous (Fraction, Fraction) pairs.
Only leaf cells materialize loss blocks (at most252 rows); parents sum exact
integer dyadic endpoints before minimization. An upper-code is an empirical
upper-bound witness, never an approximate declaration of the exact minimizer.
serialize(bounds,witness) returns JSON-safe version1; all integers use decimal
strings, Fractions are {numerator,denominator}, tuples become lists. A cell's
lo/hi arrays denote integer endpoints divided by 2**power, before row weights.
No historical files, caches, loss clipping or action deduplication are used.
"""
from fractions import Fraction
import numpy as np
try:
    from . import intervals as iv
except ImportError:
    import intervals as iv

ZERO=(Fraction(0),Fraction(0))
NAMES=('C_H','C_M','C_Z','V_missing','V_bit','U_bit')


def _plus(a,b):return a[0]+b[0],a[1]+b[1]
def _minus(a,b):return a[0]-b[1],a[1]-b[0]


def _intersection(a,b):
    out=max(a[0],b[0]),min(a[1],b[1])
    if out[0]>out[1]:raise ArithmeticError('incompatible rigorous intervals')
    return out


def _nonnegative(a):
    if a[1]<0:raise ArithmeticError('negative upper bound for nonnegative quantity')
    return max(Fraction(0),a[0]),a[1]


def _dyadic(bounds):
    lo=[float(x).as_integer_ratio() for x in bounds.lo]
    hi=[float(x).as_integer_ratio() for x in bounds.hi]
    power=max(d.bit_length()-1 for _,d in lo+hi)
    def aligned(values):return tuple(n<<(power-(d.bit_length()-1)) for n,d in values)
    return dict(power=power,lo=aligned(lo),hi=aligned(hi))


def _merge(children):
    power=max(c['power'] for c in children);width=len(children[0]['lo'])
    lo=[0]*width;hi=[0]*width
    for c in children:
        shift=power-c['power']
        for j in range(width):lo[j]+=c['lo'][j]<<shift;hi[j]+=c['hi'][j]<<shift
    return dict(power=power,lo=tuple(lo),hi=tuple(hi),n=sum(c['n'] for c in children),
                identical=all(c['identical'] for c in children))


def _minimum(cell,weight):
    lo,hi=cell['lo'],cell['hi'];denominator=1<<cell['power']
    low,high=min(lo),min(hi);upper=hi.index(high)
    possible=tuple(j for j,value in enumerate(lo) if value<=high)
    exact=None
    if cell['identical']:exact=0
    else:
        for j in possible:
            if all(hi[j]<lo[k] if k<j else hi[j]<=lo[k] for k in range(len(lo)) if k!=j):
                exact=j;break
    cell.update(upper_code=upper,possible_codes=possible,exact_code=exact)
    return Fraction(low,denominator)*weight,Fraction(high,denominator)*weight


def _gain(parent,children,weight):
    raw=_minus(_minimum(parent,weight),_sum(_minimum(c,weight) for c in children))
    if len(children)==1 or parent['identical']:return ZERO,raw
    return _nonnegative(raw),raw


def _sum(values):
    out=ZERO
    for value in values:out=_plus(out,value)
    return out


def _range_bound(children,weight):
    if len(children)<2:return ZERO
    left,right=sorted(children,key=lambda c:c['key'][-1])
    if left['identical'] and right['identical']:return ZERO
    power=max(left['power'],right['power']);n0,n1=left['n'],right['n']
    dlow=[n0*(b<<(power-right['power']))-n1*(a<<(power-left['power'])) for a,b in zip(left['hi'],right['lo'])]
    dhigh=[n0*(b<<(power-right['power']))-n1*(a<<(power-left['power'])) for a,b in zip(left['lo'],right['hi'])]
    denominator=(1<<power)*(n0+n1)
    return (Fraction(max(0,max(dlow)-min(dhigh)),denominator)*weight,
            Fraction(max(dhigh)-min(dlow),denominator)*weight)


def evaluate(y,f,ticker,quarter,missing,z):
    y,f=np.asarray(y,dtype=np.float64),np.asarray(f,dtype=np.float64)
    ticker,quarter,missing,z=map(np.asarray,(ticker,quarter,missing,z))
    n=len(y) if y.ndim==1 else 0
    if (n==0 or f.ndim!=2 or f.shape[0]!=n or f.shape[1]==0 or
            any(v.shape!=(n,) for v in (ticker,quarter,missing,z))):raise ValueError('input shapes')
    if not all(isinstance(t,(str,np.str_)) and t for t in ticker):raise ValueError('ticker strings')
    if not np.issubdtype(quarter.dtype,np.integer) or not np.isin(quarter,[1,2,3,4]).all():raise ValueError('quarter1..4')
    if not np.isin(missing,[0,1]).all() or not np.isin(z,[0,1]).all() or np.any((missing==1)&(z!=0)):
        raise ValueError('binary masks; missing implies technical z0')
    if not (np.isfinite(y).all() and (y>0).all() and np.isfinite(f).all() and (f>0).all()):
        raise ValueError('positive finite values')
    names=sorted(set(ticker.tolist()));sizes={t:int(np.count_nonzero(ticker==t)) for t in names}
    weights={t:Fraction(1,len(names)*sizes[t]) for t in names}
    keys=sorted(set(zip(ticker.tolist(),quarter.tolist(),missing.tolist(),z.tolist())))
    leaf={};cells=[]
    for key in keys:
        t,q,m,bit=key;rows=np.flatnonzero((ticker==t)&(quarter==q)&(missing==m)&(z==bit))
        loss=iv.qlike(y[rows,None],f[rows])
        cell=dict(key=key,n=len(rows),identical=bool(np.all(f[rows]==f[rows][:,[0]])),**_dyadic(iv.sum_columns(loss)))
        cell['partition']='Z';leaf[key]=cell;cells.append(cell)
    middle={};parent={};local_missing=[];local_bit=[];range_bit=[];raw_local=[]
    for key in sorted({k[:3] for k in leaf}):
        children=[leaf[k] for k in sorted(leaf) if k[:3]==key]
        cell=dict(key=key,partition='M',**_merge(children))
        cell.update(n0=sum(c['n'] for c in children if c['key'][-1]==0),
                    n1=sum(c['n'] for c in children if c['key'][-1]==1))
        middle[key]=cell;cells.append(cell)
        gain,raw=_gain(cell,children,weights[key[0]]);local_bit.append(gain)
        bound=_range_bound(children,weights[key[0]]);range_bit.append(bound)
        raw_local.append(dict(kind='bit',key=key,raw=raw,nonnegative=gain,U=bound))
    for key in sorted({k[:2] for k in middle}):
        children=[middle[k] for k in sorted(middle) if k[:2]==key]
        cell=dict(key=key,partition='H',**_merge(children));parent[key]=cell;cells.append(cell)
        gain,raw=_gain(cell,children,weights[key[0]]);local_missing.append(gain)
        raw_local.append(dict(kind='missing',key=key,raw=raw,nonnegative=gain))
    ch=_sum(_minimum(c,weights[k[0]]) for k,c in parent.items())
    cm=_sum(_minimum(c,weights[k[0]]) for k,c in middle.items())
    cz=_sum(_minimum(c,weights[k[0]]) for k,c in leaf.items())
    global_missing=_minus(ch,cm);global_bit=_minus(cm,cz)
    vm=_intersection(_sum(local_missing),_nonnegative(global_missing))
    vb=_intersection(_sum(local_bit),_nonnegative(global_bit));ub=_sum(range_bit)
    if vb[0]>ub[1]:raise ArithmeticError('certified V exceeds certified U')
    bounds=dict(zip(NAMES,(ch,cm,cz,vm,vb,ub)))
    witness=dict(version=1,rows=n,actions=f.shape[1],tickers=len(names),rows_by_ticker=sizes,
        weights=weights,cells_by_partition=dict(H=len(parent),M=len(middle),Z=len(leaf)),
        degenerate_bit_cells=sum(c['n0']==0 or c['n1']==0 for c in middle.values()),
        cells=cells,raw_local=raw_local,raw_global_missing=global_missing,
        raw_global_bit=global_bit,bit_comparison='proved' if vb[1]<=ub[0] else 'overlap',
        target=Fraction(31,100),target_status='excluded' if cz[0]>Fraction(31,100) else
        ('empirical_upper_witness' if cz[1]<=Fraction(31,100) else 'open'))
    return bounds,witness


def serialize(bounds,witness):
    """JSON-safe exact version1 representation; no float conversion or file I/O."""
    def encode(value):
        if isinstance(value,Fraction):return dict(numerator=str(value.numerator),denominator=str(value.denominator))
        if isinstance(value,bool) or value is None or isinstance(value,str):return value
        if isinstance(value,(int,np.integer)):return str(value)
        if isinstance(value,(tuple,list)):return [encode(x) for x in value]
        if isinstance(value,dict):return {str(k):encode(v) for k,v in value.items()}
        raise TypeError(type(value))
    return dict(version=1,integer_encoding='decimal-string',bounds=encode(bounds),witness=encode(witness))
