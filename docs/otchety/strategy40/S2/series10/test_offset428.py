"""Compensation and symmetric controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import support,rules428,verify428,parallel,verify
from series10.test_fx import sample
from series10.rounds import rows,sheet
from series10.rounds import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(428)==(FOLDER/'VIEWS428.csv').read_text()
    a=list(rows(428).values())
    assert len(a)==990 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from series10.test_metals import invented
from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.commodity import gross_check
    p,view=invented()
    rules428.obtain(p,view)
    with TemporaryDirectory(dir=TEMP) as folder:
        loc=Path(folder)
        root=loc/'fake'
        root.mkdir()
        (loc/'calendar02a').mkdir()
        (loc/'calendar02a/reference.npz').write_bytes(b'fictitious reference')
        for module in (parallel,verify):
            monkeypatch.setattr(module,'TEMP',loc)
            monkeypatch.setattr(module,'read',lambda days:(np.zeros(len(days),bool),np.zeros(len(days))))
        monkeypatch.setattr(verify,'payouts',lambda:SimpleNamespace(itertuples=lambda:[]))
        support.run(p,loc,428)
        module=enriched(rules428)
        sc,attr,spec=parallel.collect([parallel.calculate(p,428,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,428)
        result=dict(number=428,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify428.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(428,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==990 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES428.csv' in appendix(428,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify428.reconstruct(check,other)
        verify428.analyze(check,loc)
        result=verify.audit(check,'fake',428,root,loc,tuple(sc))
        assert result['comparisons']==572 and len(result['totals'])==11


def test_symmetric_recovery_and_oriented_loads():
    import itertools
    c=rules428.C
    domain=(-2*c-1,-2*c,-c,-c+1,0,c-1,c,2*c,2*c+1)
    for f,m,e,g in itertools.product(domain,repeat=4):
        direct=rules428.flags(f,m,e,g)
        status,v,u,w=verify428.recover(f,m,e,g)
        assert direct==(status,v) and (u,w)==(min(e,g),max(e,g))
    assert rules428.flags(c,-2*c,c,-c)[0]=='both'
    assert rules428.flags(c,-2*c,-c,c)[0]=='neutral'
    assert rules428.flags(c,-2*c-1,c,-c)[0]=='ordinary'
    assert rules428.flags(c-1,-c-1,c,-c)[0]=='ordinary'


@pytest.mark.parametrize('lag',[0,1])
def test_stop_after_fill_does_not_change_order(lag):
    p,view=invented()
    rules428.obtain(p,view)
    r,h=rules428.source(p)
    i,j=np.column_stack(np.where(r.signal))[0]
    if lag:
        # First delayed opening is initially beyond the cap.
        assert p.open[i,j,h[i,j]+1]>1.005*p.close[i,j,h[i,j]-1]
        p.open[i,j,h[i,j]+1]=p.close[i,j,h[i,j]-1]
    ids,age,level,f,prior,codes,history=p.metal[0]
    f[i:i+2]=.005
    codes[i:i+2]=-.005
    history[i:i+2,j]=[1.,0.,0.,1.]
    def order():
        q=rules428.choices(p,r,h)
        return mixed(p,q,Scenario(delay=lag),rules428.GROUPS)
    a=order()
    assert a['C'][0]['q']>0 and a['C'][0]['sell']==224
    assert a['V'][0]['sell']==62 and a['B'][0]['q']>0 and not a['A'][0]['q']
    codes[i+1]=.003
    b=order()
    assert b['C'][0]['sell']==62
    ids[i+1]=0
    d=order()
    assert d['C'][0]['sell']==d['V'][0]['sell']==224
    for field in ('day','buy','guard','posted','o','q'):
        assert a['C'][0][field]==b['C'][0][field]==d['C'][0][field]
    ids[i]=0
    e=order()
    assert e['A'][0]['q']==e['B'][0]['q']==e['T'][0]['q']>0
