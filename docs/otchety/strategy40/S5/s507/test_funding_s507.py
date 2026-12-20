from datetime import timedelta
from fractions import Fraction as Q
import pandas as pd
import pytest

from candidate.liquidity import rows
from s505.reserve import attach
from s507.funding import walk,summary
from s507.examples import stamp
from s507.test_calendar_s507 import D,P


def setup(statuses):
    records=[]
    trades=[]
    for i,status in enumerate(statuses):
        day=D+timedelta(days=i)
        known,target,due=[pd.Timestamp(stamp(day,k)) for k in (7,8,45)]
        accept=status!='OCCUPIED'
        entry=exit=pd.NaT
        if status in ('WIN','LOSS','OPEN','FLAT'):
            entry=target
            out={'WIN':110.,'LOSS':90.,'FLAT':100.,'OPEN':None}[status]
            exit=due if out else pd.NaT
            trades.append([P,entry,exit,100.,out])
            status='CLOSED' if out else 'CENSORED'
        records.append([P,'DAY',False,known,target,target,due,status,entry,exit,
                        accept,target if accept else pd.NaT])
    tape=pd.DataFrame(trades,columns='ticker vhod vyhod cena_vhoda cena_vyhoda'.split())
    requests=pd.DataFrame(records,columns=('ticker kind night known target expires due result '
                                           'entry exit accepted release').split())
    requests=requests.astype({'accepted':'bool','night':'bool'})
    return attach(requests,tape),tape,rows(tape)


def test_refusal_propagates():
    layers=setup(['BAN','FLAT','EXPIRED','WIN','WIN','PENDING'])
    a,b,c,d,e,f=walk(*layers)
    assert a['strict'] and not a['wanted'] and a['strict_after']==1
    assert b['strict_after']==Q(1999,2001) and b['kept']
    assert c['strict_gap']==Q(2,2001) and not c['strict'] and not c['wanted']
    assert d['full_short']==c['strict_gap'] and d['wanted'] and not d['kept']
    assert e['full_before']>1 and e['strict_before']<1 and not e['kept']
    assert pd.isna(f['release']) and pd.isna(f['until'])
    assert summary(*layers)==dict(accepted=6,wanted=3,reserved=2,strict=1,denied=4,
        denied_cancel=1,denied_pending=1,pending=1,cancelled=2,lost=2,different=2)


def test_pending():
    a,b=walk(*setup(['WIN','PENDING']))
    assert b['strict'] and b['strict_before']==a['strict_after'] and 0<b['strict_free']<1
    assert pd.isna(b['release']) and not b['wanted']


def test_censoring_and_malformed():
    ledger,trades,cash=setup(['OPEN','OCCUPIED'])
    a,=walk(ledger,trades,cash)
    assert a['full_after']==a['strict_after']==0 and pd.isna(a['until'])
    assert summary(ledger,trades,cash)['wanted']==1
    with pytest.raises(ValueError):
        list(walk(ledger,trades,cash.assign(buy=False)))
    with pytest.raises(ValueError):
        list(walk(ledger.assign(full_need=1.),trades,cash))
    with pytest.raises(ValueError):
        list(walk(ledger.iloc[::-1],trades,cash))


def test_empty():
    no=summary(*setup([]))
    assert no and not any(no.values())
