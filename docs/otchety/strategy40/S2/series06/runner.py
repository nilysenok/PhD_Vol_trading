"""Morning research with the previously reconciled daily ledger."""
import sys
from importlib import import_module
from series05.runner import enriched
from market import index
from k12dev import HERE,attempt,panel
from series04.runner import calculate,rights

FOLDER=HERE/'series06'


def sources(n,module):
    return [f'CARD{n}.md','ANALYSIS.md','runner.py','verify.py','test_pause.py','verify_pause.py','test_day.py','verify_day.py','publish.py',
            'verify_later.py','test_more_day.py','verify_exits.py','test_exits.py',
            'verify_lots.py','test_lots.py','verify_mix.py','test_mix.py',
            '../series05/runner.py','../series05/verify.py','../series05/verify_loss.py','../series05/PROTOCOL.md','__init__.py',f'rules{n}.py',
            '../series04/runner.py','../series04/longbook.py','../series04/verify.py','../series04/PROTOCOL.md',
            '../series03/PROTOCOL.md','../series02/PROTOCOL.md','../PROTOCOL.md','../series02/reference.py',
            '../series02/verify.py','../series02/daily.py','../series03/night.py','../series03/verify.py',
            '../series03/verify_orders.py','../book.py','../rules65.py','../rules76.py','../performance.py',
            '../market.py','../audit.py','../check_signals.py','../publish_s2.py',*getattr(module,'FILES',())]


def main(action,n,name,other=None):
    assert 258<=n<=297
    if action=='publish':
        from .publish import publish
        publish(name,other,sys.stdin.read(),FOLDER,258)
        return
    assert action in ('run','audit')
    module=import_module(f'series06.rules{n}')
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
