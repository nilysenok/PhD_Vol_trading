"""Static expected inventory of S6-07. No file or market imports."""
from decimal import Decimal
from fractions import Fraction as Q
from itertools import product

SCHEMA='e7737f0c6c51eaab6548897514c2d50f3050e32a686d323dcb0f048707cd4c27'
LABELS='REF Q AS AU AL AP A BH BL B CO CH C'.split()
DAY=LABELS[1:]
PATHS=LABELS+['E_'+k for k in DAY]
EXPECTED=dict(scores=29,support=242,tests=202,pairs=82,composition=410,masks=14400,
              omissions=2400,matched=24,means=144,distribution=864,sensitivity=1032,funnel=548,
              events=4464,price=864,amounts=300,evening=36,substitution=252,entry_bridge=36,
              threshold=72,reservation=75,ranked=75,lists=123,effects=1599,trimmed=225,scaled=123,
              joint=900,S=75,V=615,C=200,P=8100,O=900,ticker_year=2975,loss_counts=450,loss_pairs=425)
VARIABLE='strata boundaries calendar highs morning state execution time sales replacement clock days hours trades quantiles ticker_quarter drawdown'.split()
ALL=set(EXPECTED)|set(VARIABLE)
PARTS=('R1','R2')
YEARS=tuple(map(str,range(2015,2022)))
ACTIVE={'R1':YEARS[:4],'R2':YEARS[4:]}
BASE={'A':'Q AS AU AL AP'.split(),'B':'Q BH BL'.split(),'C':'Q CO CH'.split()}
DETAIL={'A':['AS','AP'],'B':['BH','BL'],'C':['CO','CH']}
CENTRES=[pre+k for pre in ('','E_') for k in BASE]
COMPARE=[(pre+k,pre+c) for pre in ('','E_') for k,v in BASE.items() for c in v]
REFERENCE=[('E_'+k,'REF') for k in BASE]
REQUIRED=COMPARE+REFERENCE
ADDED=[(pre+c,pre+'Q') for pre in ('','E_') for v in BASE.values() for c in v if c!='Q']
MATCH=[(pre+k,pre+c) for pre in ('','E_') for k,v in DETAIL.items() for c in v]
AXES=('X','K')


def support():
    return (set(product_lines(COMPARE,['both','right','bought_inside','bought_right']))|
            set(product_lines(REFERENCE,['added']))|
            set(product_lines([(k,'TIME') for k in CENTRES],['prompt']))|
            set(product_lines(MATCH,['D_left','D_right'])))


def product_lines(pairs,columns):
    for (a,b),p,k in product(pairs,PARTS,columns):
        yield (a,b,p,k)


def conditions():
    result={}
    for a,b,p,k in product_lines(REQUIRED,AXES):
        result[f'S6-07:{a}~{b}:{p}:{k}']=a[-1]
    for a,b,p,k in product_lines(MATCH,('net','move')):
        result[f'D_{k}:{a}~{b}:{p}']=a[-1]
    for a,p,k in product(CENTRES,PARTS,('day_net','day_X','prompt_net','prompt_X','vs_REF')):
        if k!='vs_REF' or a.startswith('E_'):
            result[f'{a}:{p}:{k}']=a[-1]
    return result


def numeric(raw):
    assert isinstance(raw,str) and raw and raw.strip()==raw and '_' not in raw
    x=Decimal(raw)
    assert x.is_finite()
    return x


def integer(raw):
    x=numeric(raw)
    assert x==x.to_integral_value()
    return int(x)


def bit(raw):
    assert raw in ('True','False')
    return raw=='True'


def band(h,l,c13,c14):
    assert h>l and l<=c13<=h and c14>h
    return 1+2*int(2*c13>h+l)+int(2*(c14-h)>h-l)


def masses(counts):
    assert all(type(v) is int and v>0 for v in counts.values())
    assert all(s in ('left','right') and b in range(1,5) for t,b,s in counts)
    return {(t,b):min(counts.get((t,b,k),0) for k in ('left','right')) for t,b,s in counts}


def limits(counts,weights,side,kept):
    """Minimum and maximum mass if only the count of selected purchases is known."""
    values=[]
    for (t,b),m in weights.items():
        if m>0:
            n=counts[t,b,side]
            values.append((Q(m,n),n))
    n=sum(v for _,v in values)
    assert type(kept) is int and 0<=kept<=n
    def tail(reverse):
        need=kept
        total=Q()
        for v,k in sorted(values,reverse=reverse):
            size=min(need,k)
            total+=size*v
            need-=size
        assert need==0
        return total
    return tail(False),tail(True)


def contrast(left,right,mass):
    assert type(mass) is int and mass>=0
    assert type(left) is Q and type(right) is Q
    if not mass:
        assert left==right==0
        return None
    return 10000*(left-right)/mass


def excluded(tickers,weights,base,records):
    """For each deleted ticker all cells of the other tickers keep their weights."""
    assert len(set(tickers))==17 and set(records)==set(tickers)
    assert all(t in tickers for t,_ in weights)
    mass=sum(weights.values())
    assert base[0]==mass
    for t,(w,*values) in records.items():
        assert w==mass-sum(m for (name,_),m in weights.items() if name==t)
        assert len(values)==len(base)-1 and all(type(v) is Q for v in values)
        if not w:
            assert not any(values)
    assert list(map(sum,zip(*records.values())))==[16*z for z in base]


def timing():
    return {(p,k,s) for p in PATHS for k in PARTS for s in ('DAY','NIGHT')
            if (s=='DAY' and p!='REF') or (s=='NIGHT' and (p=='REF' or p.startswith('E_')))}


assert len(ALL)==51 and len(PATHS)==25 and PATHS[23]=='E_CH'
assert len(set(REQUIRED+ADDED))==41 and len(REQUIRED)==25 and len(MATCH)==12
assert len(support())==242 and len(conditions())==202 and len(timing())==74
