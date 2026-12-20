"""Audit signed saved bar contributions and book-specific running sums. No order evaluation."""
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import math
import numpy as np
import pandas as pd

from capital05_money import WEIGHT
from r05_adapter import PAPERS,require


@dataclass(frozen=True)
class Campaign:
    static: tuple
    components: bytes
    prefix: float
    result: float
    exact: Fraction


def split(frame):
    x=frame.position.to_numpy()
    opening=frame.open.to_numpy()
    close=frame.close.to_numpy()
    previous=np.r_[0.,x[:-1]]
    jump=np.zeros_like(x)
    jump[1:]=previous[1:]*np.log(opening[1:]/close[:-1])
    inside=x*np.log(close/opening)
    dividend=previous*.87*frame['div'].to_numpy()
    fee=np.abs(x-previous)*.0005
    amount=((jump+dividend)+inside)-fee
    require(np.isfinite(amount).all() and np.isin(x,[0.,WEIGHT]).all(),'scope')
    return np.column_stack((x,previous,jump,dividend,inside,fee,amount))


def encode(data):
    return hashlib.sha256(data.tobytes(order='C')).digest()


def campaigns(frame,trades):
    actual={(r.ticker,r.vhod):r for r in trades.itertuples()}
    require(len(actual)==len(trades) and set(frame.ticker)==set(PAPERS),'identities')
    verified={}
    for p,bars in frame.groupby('ticker',sort=False):
        stamp=pd.DatetimeIndex(bars.vremya)
        require(stamp.is_unique and stamp.is_monotonic_increasing,'axis')
        data=split(bars)
        edges=data[:,0]-data[:,1]
        money=data[:,-1]
        running=np.r_[0.,np.cumsum(money)]
        entries=np.flatnonzero(edges>0)
        sales=np.flatnonzero(edges<0)
        require(len(entries)==len(sales)+int(bool(data[-1,0])),'balance')
        prior=-1
        for num,i in enumerate(entries):
            tail=num==len(sales)
            j=len(bars)-1 if tail else sales[num]
            key=p,stamp[i]
            require(prior<i<=j and key in actual,'campaign position')
            prior=j
            trade=actual.pop(key)
            require((pd.isna(trade.vyhod) if tail else trade.vyhod==stamp[j]) and
                    trade.cena_vhoda==bars.open.iat[i] and trade.ves==WEIGHT,'trade prices')
            base=float(running[i])
            block=money[i:j+1]
            current=base
            exact=Fraction()
            for v in block.tolist():
                current+=v
                exact+=Fraction.from_float(v)
            require(current.hex()==float(running[j+1]).hex() and
                    (current-base).hex()==float(trade.rezultat).hex(),'accumulation')
            fields=(None if tail else trade.vyhod,trade.cena_vhoda,
                    None if pd.isna(trade.cena_vyhoda) else trade.cena_vyhoda,
                    trade.ves,trade.storona,trade.barov,trade.prichina)
            verified[key]=Campaign(fields,encode(data[i:j+1]),base,float(trade.rezultat),exact)
        require(abs(math.fsum(money)-float(running[-1]))<=2e-12,'running error')
    require(not actual,'unexplained trades')
    return verified


def compare(first,second,union=False):
    if union:
        require(first.keys()==second.keys(),'missing trade')
    keys=first.keys()&second.keys()
    prefix=diff=0
    peak=0.
    residual=Fraction()
    def sign(v):
        return (v>0)-(v<0)
    for k in sorted(keys):
        x,y=first[k],second[k]
        require(x.static==y.static and x.components==y.components and x.exact==y.exact,
                'different postings')
        require(sign(x.result)==sign(y.result)==sign(x.exact),'campaign sign')
        for q in (x,y):
            require(abs(Fraction(q.result)-q.exact)<=Fraction(2,10**12),'posting amount')
        new=x.prefix.hex()!=y.prefix.hex()
        changed=x.result.hex()!=y.result.hex()
        require(new or not changed,'unexplained mismatch')
        prefix+=new
        diff+=changed
        peak=max(peak,abs(x.result-y.result))
        residual+=Fraction(x.result)-Fraction(y.result)
    require(peak<=2e-12 and abs(residual)<=Fraction(2,10**12),'aggregate')
    return dict(common=len(keys),prefix=prefix,changed=diff,maximum=peak,
                sum_delta=[str(residual.numerator),str(residual.denominator)])
