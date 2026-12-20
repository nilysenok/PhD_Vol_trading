"""Rebuild settled cash from the prices saved for rounds 178-179, with no market reads."""
from datetime import datetime,timezone
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_reversal import HERE,ledger,registry,require,signed,trace


def cents(value):
    require(value>0,'nonpositive value')
    return (200*value.numerator+value.denominator)//(2*value.denominator)


def payment(price,units,bp):
    amount = Fraction(str(price))*int(units)*(10000+bp)/10000
    return cents(amount),cents(amount/2000)


def reconstruct(book,bp,days):
    cash,active = ledger(book,len(days))
    expected = np.zeros_like(cash)
    held = np.zeros_like(active)
    fills = {}
    for r in book[book['q']>0]:
        day,j,q = (int(r[k]) for k in ('day','j','q'))
        h,bar = divmod(int(r['sell']),54)
        require(0<=h<=10 and r['buy']<r['due']<=r['sell'] and r['side']==1 and bar<=52,'interval')
        cost,buy = payment(r['o'],q,bp)
        proceeds,sell = payment(r['x'],q,-bp)
        require((cost,proceeds,buy+sell)==(r['debit'],r['credit'],r['fee']),'charges')
        marks = [cents(Fraction(str(v))*q) for v in r['marks'][:h]]
        changes = np.diff(np.array([cost+buy,*marks,proceeds-sell],dtype=np.int64))
        require(np.array_equal(changes[1:],r['future_net'][:h]) and changes.sum()==r['net'],'marks')
        span = slice(day,day+h+1)
        require(not held[span,j].any(),'calendar collision')
        held[span,j] = True
        expected[span,j] = changes
        fills[day,j] = (q,int(r['buy']),cost,buy)
    require(np.array_equal(expected,cash) and np.array_equal(held,active),'settlement')
    return cash,active,fills


def split(cash,days):
    daily = cash.sum(axis=1)
    drop = np.argsort(-daily,kind='stable')[:3]
    keep = np.ones(len(days),bool)
    keep[drop] = False
    early = days<np.datetime64('2019-01-01')
    total = int(daily[keep].sum())
    return dict(cents=int(daily.sum()),no3=total,early=int(daily[keep & early].sum()),
                late=int(daily[keep & ~early].sum()),no3_stock=total-int(cash[keep].sum(axis=0).max()),
                excluded=[str(days[i]) for i in drop])


def audit(emit):
    for n,r,journal,folder in registry(179):
        if n<178:
            continue
        root,pins = trace(r,journal,folder)
        emit('SOURCE',number=n,run=root.name,pins=pins)
        def raw(name):
            return BytesIO(signed(root/name,pins[name]))
        report = json.loads(raw('summary.json').read())
        with np.load(raw('signals.npz'),allow_pickle=False) as data:
            days = data['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and
                str(days[0])=='2015-03-27' and str(days[-1])=='2021-12-30','calendar')
        for scenario,bp in [('base',2),('b7',7),('b12',12),('late',2),('joint',7)]:
            with np.load(raw(scenario+'.npz'),allow_pickle=False) as books:
                ref,_,entries = reconstruct(books['D'],bp,days)
                for tag in 'DABC':
                    cash,active,fills = reconstruct(books[tag],bp,days)
                    require(fills==entries,'different purchase')
                    amounts = split(cash,days)
                    reported = report['scenarios'][scenario]['arms'][tag]
                    require(round(reported['net']*100)==amounts['cents'],'net')
                    emit('CHECKED',key=str(n)+tag,scenario=scenario,bought=len(fills),
                         nights=int(active.sum())-len(fills),result=amounts,increment=split(cash-ref,days))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'marks179_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in (Path(__file__).name,'audit_reversal.py')})
        try:
            audit(log)
            log('PASS')
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
