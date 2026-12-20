"""Two cash questions. Skipped purchases stay in the original shadow, full needs here."""
from fractions import Fraction as Q
import hashlib
from decimal import Decimal
import pandas as pd

from candidate.liquidity import canonical
from r05_adapter import require


def attach(ledger,trades):
    """Senior claim of one allocated slot per accepted request, even before cancellation."""
    cash={}
    by_key={(t.ticker,t.vhod):t for t in trades.itertuples()}
    require(len(by_key)==len(trades),'duplicate payment')
    claims=[]
    for r in ledger.itertuples():
        p=r.ticker
        before,prior,chain=cash.get(p,(Q(1),None,bytes(32)))
        if not r.accepted:
            claims.append((0.,0.,False,''))
            continue
        require(prior is None or pd.notna(prior) and prior<r.known,'premature reuse')
        need=max(Q(),1-before)
        after=before
        if pd.notna(r.entry):
            t=by_key.pop((p,r.entry))
            after-=1
            if pd.notna(t.vyhod):
                after+=Q(1999,2001)*Q(str(t.cena_vyhoda))/Q(str(t.cena_vhoda))
            prior=t.vyhod
        else:
            prior=r.release
        head=f'{p}/{r.kind}/{r.known.value}'.encode()
        chain=hashlib.sha256(chain+head+canonical(before)+canonical(need)+canonical(after)).digest()
        cash[p]=(after,prior,chain)
        claims.append((float(before),float(need),need>0,chain.hex()))
    require(not by_key,'missing cash movement')
    names=['original_free','full_need','full_short','full_chain']
    return ledger.join(pd.DataFrame(claims,columns=names).astype(
        dict(original_free='float64',full_need='float64',full_short='bool',full_chain='object')))


def check(ledger,trades):
    """Reconstruct by security and cumulative realized sale proceeds against unit debits."""
    def scalar(n):
        size=(abs(n).bit_length()+7)//8
        return bytes([int(n<0)])+size.to_bytes(4,'big')+abs(n).to_bytes(size,'big')
    def decimal(x):
        return Q(Decimal(repr(float(x))))
    require(ledger.known.notna().all() and not ledger.duplicated(['ticker','known']).any()
            and ledger.accepted.equals(ledger.release.notna()),'reservation inventory')
    excluded=ledger[~ledger.accepted]
    require(not excluded.full_short.any() and excluded.full_chain.eq('').all() and
            excluded.entry.isna().all() and not excluded.original_free.any() and
            not excluded.full_need.any(),'invalid cash claim')
    index={(r.ticker,r.vhod):r for r in trades.itertuples()}
    require(len(index)==len(trades),'ambiguous trades')
    for p,g in ledger[ledger.accepted].groupby('ticker'):
        receipts=Q(1)
        debit=0
        signature=bytes(32)
        last=None
        for r in g.sort_values('known').itertuples():
            require(last is None or pd.notna(last) and r.known>last,'reserve overlap')
            last=r.release
            previous=receipts-debit
            deficit=1-previous if previous<1 else Q(0)
            if pd.notna(r.entry):
                t=index.pop((p,r.entry))
                last=t.vyhod
                debit+=1
                if pd.notna(last):
                    receipts+=decimal(t.cena_vyhoda)*1999/(decimal(t.cena_vhoda)*2001)
            h=hashlib.sha256(signature)
            h.update(('/'.join((p,r.kind,str(r.known.value)))).encode('ascii'))
            for v in [previous,deficit,receipts-debit]:
                h.update(scalar(v.numerator))
                h.update(scalar(v.denominator))
            signature=h.digest()
            require((r.original_free,r.full_need,r.full_short,r.full_chain)==
                    (float(previous),float(deficit),bool(deficit),signature.hex()),'full cash')
    require(not index,'extra trades')
    return int(ledger.full_short.sum())
