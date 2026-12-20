"""Reconcile both cash recurrences on the original request set, including cancellations."""
from collections import Counter
from decimal import Decimal
from fractions import Fraction as Q
import pandas as pd

from candidate.liquidity import audit
from s505.reserve import check
from r05_adapter import require


def walk(ledger,trades,shadow):
    """Fixed rights. A missing sale has no proceeds. A pending order still has a claim.
    Uses exact decimal quotations. Re-read original and refused paths independently.
    """
    audit(trades,shadow)
    check(ledger,trades)
    rows={(r.ticker,r.vhod):r for r in shadow.itertuples()}
    payments={(r.ticker,r.vhod):r for r in trades.itertuples()}
    counts=Counter()
    for p,group in ledger.groupby('ticker',sort=False):
        require(group.known.is_monotonic_increasing and group.known.is_unique,'cash order')
        full=available=Q(1)
        released=None
        for r in group.itertuples():
            counts['rights']+=1
            if not r.accepted:
                counts['blocked']+=1
                require(r.result in ('OCCUPIED','RESERVED','NIGHT_LOCK','SPENT'),'reason')
                continue
            require(released is None or pd.notna(released) and r.known>released,'premature reuse')
            counts['accepted']+=1
            before,original=available,full
            enough=available>=1
            counts['strict_reserved' if enough else 'strict_denied']+=1
            require(r.original_free==float(full) and float(max(Q(),1-full))==r.full_need,
                    'full balance')
            filled=pd.notna(r.entry)
            if filled:
                key=p,r.entry
                t,step=payments.pop(key),rows.pop(key)
                require(r.release==r.entry and (r.exit==t.vyhod or
                        pd.isna(r.exit) and pd.isna(t.vyhod)),'trade clock')
                proceeds=Q()
                if pd.notna(t.vyhod):
                    proceeds=(Q(Decimal(repr(float(t.cena_vyhoda))))*1999/
                              (Q(Decimal(repr(float(t.cena_vhoda))))*2001))
                released=t.vyhod
                full=full+proceeds-1
                if enough:
                    available=available+proceeds-1
                require(step.before==float(before) and step.buy==enough and
                        step.after==float(available),'strict balance')
                counts['wanted']+=1
                counts['strict_filled' if enough else 'strict_lost']+=1
            elif r.result=='PENDING':
                released=pd.NaT
                counts['pending']+=1
                counts['strict_pending']+=int(enough)
            else:
                require(r.result in ('EXPIRED','BAN') and r.target<=r.release<=r.expires,
                        'cancellation')
                released=r.release
                counts['cancelled']+=1
                counts['strict_cancelled']+=int(enough)
            yield dict(ticker=p,kind=r.kind,known=r.known,release=(r.release if r.result!='PENDING'
                       else pd.NaT),until=released,result=r.result,full_before=original,
                       full_free=original-1,full_short=max(0,1-original),full_after=full,
                       strict_before=before,strict_free=before-int(enough),strict_gap=max(0,1-before),
                       strict_after=available,strict=enough,wanted=filled,kept=filled and enough)
    require(not payments and not rows and counts['rights']==len(ledger)==
            counts['accepted']+counts['blocked'] and
            counts['accepted']==counts['pending']+counts['wanted']+counts['cancelled'] and
            counts['strict_reserved']==counts['strict_pending']+counts['strict_filled']+
            counts['strict_cancelled'] and
            counts['accepted']==counts['strict_reserved']+counts['strict_denied'] and
            counts['wanted']==counts['strict_filled']+counts['strict_lost'],'cash groups')


def summary(ledger,trades,shadow):
    result=Counter(dict(accepted=0,wanted=0,reserved=0,strict=0,denied=0,denied_cancel=0,
                        denied_pending=0,pending=0,cancelled=0,lost=0,different=0))
    for row in walk(ledger,trades,shadow):
        result['accepted']+=1
        result['wanted']+=row['wanted']
        result['reserved']+=row['strict']
        result['strict']+=row['kept']
        result['denied']+=not row['strict']
        cancel=row['result'] in ('EXPIRED','BAN')
        pending=row['result']=='PENDING'
        result['pending']+=pending
        result['cancelled']+=cancel
        result['denied_pending']+=pending and not row['strict']
        result['denied_cancel']+=cancel and not row['strict']
        result['lost']+=row['wanted'] and not row['kept']
        result['different']+=row['strict_before']!=row['full_before']
    require(result['denied']==result['denied_cancel']+result['denied_pending']+result['lost'],
            'denial decomposition')
    return dict(result)
