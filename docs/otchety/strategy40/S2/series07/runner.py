"""Waiting before execution with the previously reconciled daily ledger."""
import sys
from importlib import import_module
from series05.runner import enriched
from market import index
from k12dev import HERE,attempt,panel
from series04.runner import calculate,rights

FOLDER=HERE/'series07'


def sources(n,module):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','verify.py','test_wait.py','test_across.py','test_capacity.py','test_retry.py','test_prior.py','test_final.py','test_queue.py','verify_queue.py','verify_final.py','verify_prior.py','verify_retry.py','verify_capacity.py','test_filters.py','verify_filters.py','filters.py','test_late.py','verify_late.py','late.py','test_evening.py','verify_evening.py','evening.py','test_sales.py','verify_sales.py','at_open.py','across.py','verify_across.py','verify_wait.py','verify_dusk.py','orders.py',
            '../series06/publish.py','../series06/at_open.py','../series06/verify_day.py',
            '../series06/PROTOCOL.md','../series06/rules267.py','../series06/rules268.py',
            '../series03/rules153.py','../series04/rules180.py',
            '../series05/runner.py','../series05/verify.py','../series05/verify_loss.py','../series05/PROTOCOL.md','__init__.py',f'rules{n}.py',
            '../series04/runner.py','../series04/longbook.py','../series04/verify.py','../series04/PROTOCOL.md',
            '../series03/PROTOCOL.md','../series02/PROTOCOL.md','../PROTOCOL.md','../series02/reference.py',
            '../series02/verify.py','../series02/daily.py','../series03/night.py','../series03/verify.py',
            '../series03/verify_orders.py','../book.py','../rules65.py','../rules76.py','../performance.py',
            '../market.py','../audit.py','../check_signals.py','../publish_s2.py',*getattr(module,'FILES',())]


def main(action,n,name,other=None):
    assert 298<=n<=337
    if action=='publish':
        from series06.publish import publish
        publish(name,other,sys.stdin.read(),FOLDER,298)
        return
    assert action in ('run','audit')
    module=import_module(f'series07.rules{n}')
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
