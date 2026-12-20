"""One preliminary comparison followed by the frozen trade and independent audit."""
import sys
import json
from importlib import import_module
import numpy as np
from k12dev import panel,write
from market import index
from series04.runner import rights
from series05.runner import enriched
from book import price,charge
from .access import attempt,FOLDER,completed,LOG
from . import parallel,screen
from .registry import rows


def delay_change(x,y):
    # A single decision and two previously declared execution scenarios.
    assert np.array_equal(x['day'],y['day']) and np.array_equal(x['j'],y['j'])
    assert np.array_equal(x['buy']+1,y['buy'])
    pair=(x['q']>0)&(y['q']>0)
    assert np.array_equal(x['sell'][pair],y['sell'][pair])
    assert np.array_equal(x['x'][pair],y['x'][pair])
    common=0
    for a,b in zip(x[pair],y[pair]):
        q=int(min(a['q'],b['q']))
        common+=sum(charge(q,price(a['o'],2)))-sum(charge(q,price(b['o'],2)))
    size=int((y['net'][pair]-x['net'][pair]).sum())-common
    plus=(x['q']==0)&(y['q']>0)
    lost=(x['q']>0)&(y['q']==0)
    added=int(y['net'][plus].sum())
    missed=int(x['net'][lost].sum())
    delta=int(y['net'].sum()-x['net'].sum())
    assert common+size+added-missed==delta
    return dict(both=pair.sum(),changed=(x['o'][pair]!=y['o'][pair]).sum(),
                base_guard=(x['status']=='guard').sum(),late_guard=(y['status']=='guard').sum(),
                price=common/100,size=size/100,new=plus.sum(),lost=lost.sum(),
                added=added/100,missed=missed/100,delta=delta/100)


def gross_check(output,prior):
    with np.load(prior/'opportunities.npz') as data:
        old=data['T']
    with np.load(output/'base.npz') as data,np.load(output/'late.npz') as delayed:
        current=data['T']
        lag={k:delay_change(data[k],delayed[k]) for k in data.files}
    for col in ('day','j','buy'):
        assert np.array_equal(old[col],current[col])
    common=(old['q']>0)&(current['q']>0)
    for col in ('o','x','sell','guard'):
        assert np.array_equal(old[col][common],current[col][common])
    write(output/'comparison.json',dict(lag=lag,orders=len(old),matched=common.sum(),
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
            check.delay_proof(prior['run'])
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
