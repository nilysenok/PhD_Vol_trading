"""One preliminary comparison followed by the frozen trade and independent audit."""
import sys
import json
from importlib import import_module
import numpy as np
from k12dev import panel,write
from market import index
from series04.runner import rights
from series05.runner import enriched
from series06.publish import publish
from .access import attempt,FOLDER,completed,LOG
from . import parallel,screen
from .registry import rows


def gross_check(output,prior):
    with np.load(prior/'opportunities.npz') as data:
        old=data['T']
    with np.load(output/'base.npz') as data:
        current=data['T']
    for col in ('day','j','buy'):
        assert np.array_equal(old[col],current[col])
    common=(old['q']>0)&(current['q']>0)
    for col in ('o','x','sell','guard'):
        assert np.array_equal(old[col][common],current[col][common])
    write(output/'comparison.json',dict(orders=len(old),matched=common.sum(),
        size=((old['q']!=current['q'])&common).sum(),other=((old['q']>0)!=(current['q']>0)).sum(),
        change=int(current['net'].sum()-old['net'].sum())/100))


def main(role,n,name,other=None):
    assert 418<=n<=457
    if role=='publish':
        from .outcomes import publish_checked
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
            parallel.audit(p,name,n,output,FOLDER)
        else:
            rule.obtain(p,views['usd'])
            if role=='screen':
                screen.run(p,output)
            else:
                p.screen_ok=json.loads((prior['screen']/'screen.json').read_text())['ok']
                p.rights=rights(p)
                parallel.run(p,enriched(rule),output,n)
                gross_check(output,prior['screen'])


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),*sys.argv[3:])
