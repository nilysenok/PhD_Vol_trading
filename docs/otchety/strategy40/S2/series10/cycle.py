"""Dispatch only reviewed series 10 rounds with a unique signed admission."""
import sys
import json
from importlib import import_module
from k12dev import panel
from market import index
from series04.runner import rights
from series05.runner import enriched
from .session import attempt,FOLDER
from . import parallel,study
from .runner import gross_check


def main(role,n,name,other=None):
    assert 420<=n<=422
    if role=='publish':
        from .register import publish_checked
        publish_checked(n,name,other,sys.stdin.read())
        return
    assert (role=='audit')==(other is not None)
    rule=import_module(f'series10.rules{n}')
    check=import_module(f'series10.verify{n}')
    with attempt(n,role,other or name,name if other else None) as (output,views,prior):
        p=panel()
        index(p)
        if role=='audit':
            check.reconstruct(p,views['usd'])
            check.analyze(p,prior['screen'])
            check.delay_proof(prior['run'])
            parallel.audit(p,name,n,output,FOLDER)
        else:
            rule.obtain(p,views['usd'])
            if role=='screen':
                study.run(p,output,n)
            else:
                p.screen_ok=json.loads((prior['screen']/'screen.json').read_text())['ok']
                p.rights=rights(p)
                parallel.run(p,enriched(rule),output,n)
                gross_check(output,prior['screen'])


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
