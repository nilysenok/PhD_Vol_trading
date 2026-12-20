"""Reconcile five scenarios of the first twelve S2 multi-session rounds."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_marks179 import reconstruct
from audit_reversal import HERE, registry, require, signed, trace
from audit_wait185 import CASES


MONEY='12cd5d58385267e1133c2d4f01de279e4c225fbf68df511e83b171ab86bc7118'


def cuts(net,dates):
    pnl=net.sum(axis=1)
    best=np.argsort(-pnl,kind='stable')[:3]
    keep=np.ones(len(dates),bool)
    keep[best]=False
    leader=int(net[keep].sum(axis=0).argmax())
    remaining=net.copy()
    remaining[:,leader]=0
    early=dates<np.datetime64('2019-01-01')
    return dict(days=[str(dates[t]) for t in best],leader=leader,
                both=[int(pnl[keep&mask].sum()) for mask in (early,~early)],
                stock=[int(remaining[keep&mask].sum()) for mask in (early,~early)])


def check(emit):
    rows=[json.loads(line) for line in signed(HERE/'reversal189_01.jsonl',MONEY).splitlines()]
    require(rows[-1]['event']=='PASS' and rows[0]['last']==189,'prior audit')
    ref={r['key']:r['results'] for r in rows if r['event']=='CHECKED'}
    require(len(ref)==396,'past candidates')
    eligible={key for key,results in ref.items() if all(x['no_top3']>0 for x in results.values())
              and int(key[:-1])>=178}
    covers={}
    for n,r,journal,src in registry(189):
        if n<178:
            continue
        folder,pins=trace(r,journal,src)
        emit('SOURCE',n=n,id=folder.name,pins=pins)
        def raw(name):
            return BytesIO(signed(folder/name,pins[name]))
        report=json.loads(raw('summary.json').read())
        with np.load(raw('signals.npz'),allow_pickle=False) as data:
            dates=data['days'].astype('datetime64[D]')
        require(len(dates)==1709 and np.all(dates[1:]>dates[:-1]) and
                str(dates[0])=='2015-03-27' and str(dates[-1])=='2021-12-30','calendar')
        for mode,bp in CASES.items():
            with np.load(raw(mode+'.npz'),allow_pickle=False) as books:
                for tag in 'ABC':
                    key=str(n)+tag
                    cash,active,buys=reconstruct(books[tag],bp,dates)
                    result=cuts(cash,dates)
                    require(round(report['scenarios'][mode]['arms'][tag]['net']*100)==cash.sum(),'pnl')
                    if mode!='b12':
                        record=ref[key][mode]
                        require(record['cents']==cash.sum() and
                                record['no_top3']==sum(result['both']),'past amounts')
                    covers.setdefault(key,{})[mode]=result
                    emit('DETAIL',key=key,mode=mode,trades=len(buys),active=int(active.sum()),**result)
    require(len(covers)==36 and all(set(x)==set(CASES) for x in covers.values()),'scenarios')
    for modes in (['joint'],['base','b7','late','joint'],list(CASES)):
        for test in ('total','both','stock_total','stock'):
            def passes(r):
                amounts=r['stock' if test.startswith('stock') else 'both']
                return (sum(amounts) if test.endswith('total') else min(amounts))>0
            keys=sorted(k for k in eligible if all(passes(covers[k][m]) for m in modes))
            emit('COHORT',modes=modes,test=test,keys=keys)


if __name__=='__main__':
    target,=sys.argv[1:]
    require(re.fullmatch(r'cuts189_[0-9]{2}\.jsonl',target),'output name')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            record=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(record,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',source=MONEY,scope='178-189, ABC',code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in (Path(__file__).name,'audit_marks179.py','audit_wait185.py','audit_reversal.py')})
        try:
            check(log)
            log('PASS')
        except BaseException as exc:
            log('ERROR',error=str(exc)[:220])
            raise
