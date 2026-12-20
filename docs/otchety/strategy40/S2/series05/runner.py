"""Morning research with the previously reconciled daily ledger."""
import sys
from importlib import import_module
from types import SimpleNamespace
import numpy as np
from market import index
from k12dev import HERE,attempt,panel
from series04.runner import calculate,rights

FOLDER=HERE/'series05'


def sources(n,module):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','verify.py','test_second.py','test_tail.py','verify_loss.py','verify_orders.py','verify_final.py','__init__.py',f'rules{n}.py',
            '../series04/runner.py','../series04/longbook.py','../series04/verify.py','../series04/PROTOCOL.md',
            '../series03/PROTOCOL.md','../series02/PROTOCOL.md','../PROTOCOL.md','../series02/reference.py',
            '../series02/verify.py','../series02/daily.py','../series03/night.py','../series03/verify.py',
            '../series03/verify_orders.py','../book.py','../rules65.py','../rules76.py','../performance.py',
            '../market.py','../audit.py','../check_signals.py','../publish_s2.py',*getattr(module,'FILES',())]


def tails(net,split):
    a=net.copy()
    a[np.argsort(-a.sum(1),kind='stable')[:3]]=0
    a[:,a.sum(0).argmax()]=0
    return [v.sum()/100 for v in np.split(a,[split])]


def enriched(module):
    def detail(p,b,arr,cfg):
        extra=module.detail(p,b,arr,cfg) if hasattr(module,'detail') else {}
        for k,r,_ in module.PAIRS:
            v=extra.setdefault(k,{})
            v.update(cut=tails(arr[k]['net'],p.split),
                     delta_cut=tails(arr[k]['net']-arr[r]['net'],p.split))
        return extra
    result=SimpleNamespace(**vars(module))
    result.detail=detail
    return result


def main(action,n,name,other=None):
    assert 218<=n<=257
    if action=='publish':
        from publish_s2 import publish
        publish(name,other,sys.stdin.read(),FOLDER,218)
        return
    assert action in ('run','audit')
    module=import_module(f'series05.rules{n}')
    with attempt(other if action=='audit' else name,sources(n,module),FOLDER) as output:
        p=panel()
        index(p)
        if action=='run':
            p.rights=rights(p)
            if getattr(module,'VARIABLE',False):
                from .at_open import calculate as run
            else:
                run=calculate
            run(p,enriched(module),output,n)
        else:
            from .verify import audit
            audit(p,name,n,output,FOLDER)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
