"""Common choice, joint risk and subsequent changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import support,rules427,verify427,parallel,verify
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
    assert sheet(427)==(FOLDER/'VIEWS427.csv').read_text()
    a=list(rows(427).values())
    assert len(a)==1067 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from series10.test_metals import invented
from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.commodity import gross_check
    p,view=invented()
    rules427.obtain(p,view)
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
        support.run(p,loc,427)
        module=enriched(rules427)
        sc,attr,spec=parallel.collect([parallel.calculate(p,427,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,427)
        result=dict(number=427,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify427.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(427,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1067 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES427.csv' in appendix(427,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify427.reconstruct(check,other)
        verify427.analyze(check,loc)
        result=verify.audit(check,'fake',427,root,loc,tuple(sc))
        assert result['comparisons']==704 and len(result['totals'])==11


def setup(n=3):
    from series04.longbook import order
    p,view=invented()
    rules427.obtain(p,view)
    mask=np.zeros(p.open.shape[:2],bool)
    mask[112,:n]=True
    src=order(p,np.full(mask.shape,-.01),np.ones(mask.shape),mask,224,2)
    for lag in (0,1):
        ids,age,level,f,prior,codes,history=p.metal[lag]
        f[112:114]=1.
        codes[112:114]=1.
        history[112:114,:,:]=[-1.,0.,0.,-1.]
    return p,src


def test_strict_majority_zero_and_absent():
    p,r=setup(4)
    h=p.metal[0][-1]
    h[112,2:,0]=0.
    h[112,2:,3]=0.
    a=rules427.permits(p,r)
    assert a['A'][112].sum()==2 and p.regressors[112,0,0][1]==(.5,0.)
    h[112,2,0]=h[112,2,3]=-6.e-11
    a=rules427.permits(p,r)
    assert not a['A'][112].any()
    h[112,2,0]=-4.e-11
    assert rules427.permits(p,r)['A'][112].sum()==2
    p.metal[0][3][112]=0.
    assert rules427.permits(p,r)['A'][112].sum()==2
    assert p.regressors[112,0,0][0][-1]==1
    h[112,1,-1]=np.nan
    assert rules427.permits(p,r)['A'][112].sum()==2
    assert p.band[0][112,0]=='no_fit' and p.regressors[112,0,0][0][-1]==0
    p.metal[0][0][112]=0
    assert rules427.permits(p,r)['A'][112].sum()==2
    assert p.band[0][112,0]=='no_update' and p.regressors[112,0,0][1]==(0.,0.)


@pytest.mark.parametrize('delay',[0,1])
def test_no_replacement_and_no_early_knowledge(delay):
    p,r=setup()
    p.metal[0][-1][112,2]=[1.,0.,0.,-5.]
    p.open[112,2,2+delay]=150.
    def trial():
        p.later={}
        p.execute=rules427.execute
        ok=rules427.permits(p,r)
        orders=rules427.install(p,r,dict.fromkeys(rules427.BOOKS,2),ok)
        return mixed(p,orders,Scenario(delay=delay),rules427.GROUPS)
    b=trial()
    assert list(b['B']['status'][1:])==['filter','guard']
    assert list(b['T']['q']>0)==[True,True,False]
    assert not b['A']['q'].any()
    assert list(b['C']['sell'][:2])==[62,62]
    p.metal[0][0][113]=0
    c=trial()
    assert list(c['C']['sell'][:2])==[224,224]
    assert list(c['N']['sell'][:2])==[62,62]
    for k in b:
        for name in ('day','buy','guard','posted','o','q'):
            assert np.array_equal(b[k][name],c[k][name])


def test_simultaneous_minimum():
    v={k:dict(capital_time=[exp],simultaneous=[money])
       for k,exp,money in zip('ATPI',[4.,2.,3.,1.],[16.,10.,30.,9.])}
    assert rules427.loss(v,'A',0)==(1.,1)
    v['I']['capital_time'][0]=0.
    assert rules427.loss(v,'A',0)==(0.,0)
