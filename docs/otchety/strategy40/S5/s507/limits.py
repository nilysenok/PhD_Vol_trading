"""Fixed incoming and subsequent trades. Evaluate executable opening marks only.
Amounts are fractions of one slot. Keep all counterfactuals separate from the booked sums.
"""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import math

from capital05_money import WEIGHT
from r05_adapter import require


@dataclass(frozen=True)
class Load:
    incoming: int = 0
    count: int = 0

    def __add__(self,other):
        return Load(self.incoming+other.incoming,self.count+other.count)


@dataclass(frozen=True)
class Day:
    length: int
    rate: float
    base: Load=Load()

    def charge(self,extra=Load()):
        # Base is everything except the evaluated subset on the same FULL grid.
        total=self.base+extra
        require(type(total.incoming) is int and total.incoming in (0,1) and
                type(self.length) is type(total.count) is int and self.length>0 and
                0<=total.count<=self.length and math.isfinite(self.rate),'load')
        return self.rate*max(WEIGHT*total.incoming,WEIGHT*total.count/self.length)

    def marginal(self,extra):
        return self.charge(extra)-self.charge()


def charges(day,claims,remove):
    """Fixed additive reporting order versus the incremental cost of the removed group.
    A key is (night, initial entry stamp), with a single owner per date and bar.
    """
    require(day.base==Load() and set(remove)<=claims.keys() and
            len({t for n,t in claims})==len(claims),'claims')
    allocated={}
    total=other=Load()
    for key in sorted(claims,key=lambda k:(not k[0],k[1])):
        item=claims[key]
        day.charge(item)
        new=total+item
        allocated[key]=day.charge(new)-day.charge(total)
        total=new
        if key not in remove:
            other+=item
    cost=day.charge(total)
    require(abs(math.fsum(allocated.values())-cost)<2e-12,'attribution')
    return allocated,cost,cost-day.charge(other)


@dataclass(frozen=True)
class Bar:
    stamp: datetime
    opening: float
    closing: float
    payout: float=0.


@dataclass(frozen=True)
class Amount:
    gross: float=0.
    fee: float=0.
    rf: float=0.

    @property
    def net(self):
        return self.gross-self.fee

    @property
    def x(self):
        return self.net-self.rf

    @property
    def ratio(self):
        cost=self.fee+self.rf
        return self.gross/cost if cost>0 else None


@dataclass(frozen=True)
class Choice:
    index: int
    stamp: datetime
    sale: bool
    price: float
    dividend: float
    amount: Amount
    parts: tuple

    def get(self,part):
        require(part in (0,1,2),'financial part')
        return self.amount if not part else self.parts[part-1]


def sum_amounts(parts):
    return Amount(*(math.fsum(getattr(v,k) for v in parts) for k in ('gross','fee','rf')))


def choices(rows,days,sold,*,prior=False,following=False):
    """rows is the full contiguous tape I…S or I…last mark, inclusive.
    prior and following indicate other positions immediately before I and at S.
    Intra-campaign positions are disjoint by construction. No altered next order.
    """
    require(rows and all(type(b) is bool for b in (sold,prior,following))
            and (sold or not following) and (len(rows)>1 or not sold),'scope')
    require(all(a.stamp<b.stamp for a,b in zip(rows,rows[1:])) and
            all(a.opening>0 and a.closing>0 and all(math.isfinite(x) for x in
                (a.opening,a.closing,a.payout)) for a in rows),'observation')
    active=defaultdict(int)
    for r in rows:
        active[r.stamp.date()]+=1
    require(all(d in days and n<=days[d].length for d,n in active.items()),'financial grid')
    # A same-bar change of owner can save one fee that the other path would have paid.
    # This is the difference |x| -> |0| at the shared boundary.
    fee=0.0005*WEIGHT
    purchase=-fee if prior else fee
    entered=rows[0].stamp.date()
    current=None
    prefix=[[],[]]
    count=0
    gross=[]
    dividends=[]

    def estimate(i,bar,sale):
        d=bar.stamp.date()
        finish=-fee if following and i==len(rows)-1 else fee
        cost=(purchase if d==entered else 0.)+(finish if sale else 0.)
        extra=Load(int(d!=entered),count)
        today=Amount(math.fsum(gross),cost,days[d].marginal(extra))
        parts=tuple(sum_amounts(v+([today] if (d.year<=2018)==(j==0) else []))
                    for j,v in enumerate(prefix))
        price=math.log((bar.opening if sale else bar.closing)/rows[0].opening)
        paid=math.fsum(dividends)
        amount=sum_amounts(parts)
        require(abs(amount.gross-(WEIGHT*price+paid))<=2e-12,'gap, dividend and body')
        return Choice(i,bar.stamp,sale,price,paid,amount,parts)

    for i,bar in enumerate(rows):
        d=bar.stamp.date()
        if d!=current:
            if current is not None:
                z=Load(int(current!=entered),count)
                prefix[int(current.year>2018)].append(Amount(math.fsum(gross),
                    purchase if current==entered else 0.,days[current].marginal(z)))
            current=d
            count=0
            gross=[]
        gap=div=0.
        if i:
            gap=WEIGHT*math.log(bar.opening/rows[i-1].closing)
            div=(WEIGHT*0.87)*bar.payout
            dividends.append(div)
            gross.append(gap+div)
            yield estimate(i,bar,True)
            if sold and i==len(rows)-1:
                return
            gross.pop()
        count+=1
        gross.append((gap+div)+WEIGHT*math.log(bar.closing/bar.opening))
        if i==len(rows)-1:
            yield estimate(i,bar,False)


def best(variants,part=0):
    """Unobserved sales have no indicator. Holdings are never synthetic sales."""
    sales=[r for r in variants if r.sale]
    require(variants and sales==list(variants[:len(sales)]) and len(variants)-len(sales)<=1
            and all(a.stamp<b.stamp for a,b in zip(sales,sales[1:])),'opening order')
    result={'observed':len(sales),'actual':variants[-1],'hold':None if variants[-1].sale else variants[-1]}
    if not part:
        result['price']=max(sales,key=lambda v:v.price,default=None)
    for metric in ('gross','net','x'):
        def value(v):
            return getattr(v.get(part),metric)
        result[metric]=max(sales,key=value,default=None)
        result['upper_'+metric]=max(variants,key=value)
    return result


def target(n,years,fee,evening=0.):
    """Average required gross per buy, in bp on purchased nominal."""
    require(type(n) is int and n>=0 and years in (3,4,7) and math.isfinite(fee)
            and math.isfinite(evening),'target')
    return ((0.018*years*17+fee-evening)*10000/(n*WEIGHT)) if n else None
