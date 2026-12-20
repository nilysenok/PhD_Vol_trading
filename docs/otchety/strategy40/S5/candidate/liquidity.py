"""A separate no-credit shadow. The trading book never reads this diagnostic."""
from decimal import Decimal
from fractions import Fraction as Q
import hashlib

import pandas as pd

from r05_adapter import PAPERS, require

SCHEMA = {'ticker':'object','vhod':'datetime64[ns]','before':'float64','buy':'bool','deficit':'float64',
          'after':'float64','sequence':'int64','sign_before':'int8','sign_after':'int8',
          'short':'bool','chain':'object'}


def integer(x):
    size = (abs(x).bit_length()+7)//8
    return bytes([int(x<0)])+size.to_bytes(4,'big')+abs(x).to_bytes(size,'big')


def canonical(x):
    return integer(x.numerator)+integer(x.denominator)


def rows(trades,start=Q(1)):
    """Cash available in each slot until the next entry, with exact transaction arithmetic."""
    require(isinstance(start,Q) and 0<=start<=1,'initial')
    fee = Q(1,2000)
    x = Q(2000,2001)
    debit = x*(1+fee)
    result = []
    for p,group in trades.groupby('ticker',sort=True):
        require(p in PAPERS,'symbol')
        free,last,chain = start,None,bytes(32)
        for i,t in enumerate(group.sort_values('vhod').itertuples(),1):
            require(pd.notna(t.vhod) and (last is None or pd.notna(last) and t.vhod>last)
                    and (pd.isna(t.vyhod) or t.vyhod>t.vhod),'ambiguous or overlapping interval')
            last = t.vyhod
            prior = free
            price = Q(str(t.cena_vhoda))
            require(price>0,'opening')
            exit_price = None if pd.isna(last) else Q(str(t.cena_vyhoda))
            require(exit_price is None or exit_price>0,'sale')
            missing = max(Q(0),debit-prior)
            if not missing:
                free -= debit
                if exit_price is not None:
                    free += (x/price)*exit_price*(1-fee)
            alive = int(pd.isna(last))
            key = p.encode()+b'\x00'+integer(i)+integer(t.vhod.value)+integer(0 if alive else last.value)
            states = b''.join(canonical(v) for v in (price,exit_price or Q(0),prior,missing,free))
            chain = hashlib.sha256(chain+key+bytes([int(not missing),alive])+states).digest()
            result.append((p,t.vhod,float(prior),not missing,float(missing),float(free),i,
                           (prior>0)-(prior<0),(free>0)-(free<0),bool(missing),chain))
    frame = pd.DataFrame(result,columns=SCHEMA).astype(SCHEMA)
    require(len(frame)==len(trades),'cash coverage')
    return frame


def audit(trades,shadow,start=Q(1)):
    """Second balance recurrence with a separate encoding and one-for-one chain replay."""
    require(len(trades)==len(shadow) and list(shadow)==list(SCHEMA),'shadow shape')
    def enc(k):
        width = max(0,(k.bit_length()+7)//8)
        return (b'\1' if k<0 else b'\0')+width.to_bytes(4,'big')+abs(k).to_bytes(width,'big')
    def amount(v):
        return Q(Decimal(repr(float(v))))
    funds,signature,seq,release = {},{},{},{}
    for t,r in zip(trades.sort_values(['ticker','vhod']).itertuples(),shadow.itertuples()):
        symbol = t.ticker
        require(r.ticker==symbol and t.vhod==r.vhod and symbol in PAPERS,'shadow key')
        seq[symbol]=seq.get(symbol,0)+1
        require(seq[symbol]==r.sequence and (symbol not in release or t.vhod>release[symbol]),'ordering')
        opening = amount(t.cena_vhoda)
        done = pd.notna(t.vyhod)
        closing = amount(t.cena_vyhoda) if done else Q(0)
        require(opening>0 and (not done or closing>0 and t.vyhod>t.vhod),'prices')
        prior = funds.get(symbol,start)
        buy = prior>=1
        short = Q(0) if buy else 1-prior
        funds[symbol] = prior-1+closing*1999/(opening*2001) if buy else prior
        release[symbol] = t.vyhod if done else pd.Timestamp.max
        end = funds[symbol]
        require((r.before,r.after,r.deficit,r.buy,r.short)==
                (float(prior),float(end),float(short),buy,not buy) and
                (r.sign_before,r.sign_after)==(int(prior>0),int(end>0)),'shadow balance')
        h = hashlib.sha256(signature.get(symbol,bytes(32)))
        h.update(symbol.encode('ascii')+bytes(1))
        for n in (r.sequence,r.vhod.value,t.vyhod.value if done else 0):
            h.update(enc(n))
        h.update(bytes([buy,not done]))
        for z in [opening,closing,prior,short,end]:
            h.update(enc(z.numerator))
            h.update(enc(z.denominator))
        signature[symbol] = h.digest()
        require(r.chain==signature[symbol],'shadow signature')
    return dict(n=len(shadow),underfunded=int(shadow.short.sum()),zero=int((shadow.sign_after==0).sum()))
