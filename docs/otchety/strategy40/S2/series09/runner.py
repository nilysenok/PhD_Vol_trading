"""Range displacement with the previously reconciled daily ledger."""
import sys
from importlib import import_module
from series05.runner import enriched
from market import index
from k12dev import HERE,attempt,panel
from series04.runner import calculate,rights

FOLDER=HERE/'series09'


def sources(n,module):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','verify.py','corridor.py','verify_prices.py','test_prices.py',
            '../series08/PROTOCOL.md','../series08/verify_fixed.py','../series08/verify_horizon.py',
            '../series07/PROTOCOL.md','../series07/verify_final.py','../series07/verify_prior.py',
            '../series07/verify_sales.py','../series07/verify_wait.py','../series07/at_open.py',
            '../series07/orders.py','../series07/rules311.py','../series07/rules332.py',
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
    assert 378<=n<=417
    if action=='publish':
        from series06.publish import publish
        publish(name,other,sys.stdin.read(),FOLDER,378)
        return
    assert action in ('run','audit') or (n==389 and action in ('speed','replay'))
    parallel=action in ('speed','replay') or n>=390
    module=import_module(f'series09.rules{n}')
    files=sources(n,module)+(['parallel.py','test_parallel.py','REVIEW387-389.md'] if parallel else [])
    with attempt(other if action in ('audit','replay') else name,files,FOLDER) as output:
        p=panel()
        index(p)
        if action in ('run','speed'):
            p.output=output
            p.rights=rights(p)
            if parallel:
                from .parallel import run
            elif getattr(module,'VARIABLE',False):
                from series07.at_open import calculate as run
            else:
                run=calculate
            run(p,enriched(module),output,n)
        else:
            if parallel:
                from .parallel import audit
            else:
                from .verify import audit
            audit(p,name,n,output,FOLDER)
        if action in ('speed','replay'):
            from .parallel import compare
            compare(output,FOLDER,'r389a' if action=='speed' else 'v389a')


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
