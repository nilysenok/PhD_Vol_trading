"""Simultaneous evening labels, hypothetical next-day publication and morning orders."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import study,rules422,verify422,parallel,verify
from series10.test_fx import sample
from series10.study import rows,sheet
from series10.register import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(422)==(FOLDER/'VIEWS422.csv').read_text()
    a=list(rows(422).values())
    assert len(a)==780 and sum(v[0]=='screen' for v in a)==76
    assert sum(v[4]=='primary' for v in a)==3



def booked():
    p,view=sample()
    p.close[:,:,1]=94.
    p.close[97:120:2,0,1]=102.
    return p,view


def test_all_held_books_and_both_deliveries(monkeypatch):
    from series10.runner import gross_check
    p,view=booked()
    rules422.obtain(p,view)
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
        study.run(p,loc,422)
        module=enriched(rules422)
        sc,attr,spec=parallel.collect([parallel.calculate(p,422,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,422)
        result=dict(number=422,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify422.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(422,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==780 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES422.csv' in appendix(422,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=booked()
        verify422.reconstruct(check,other)
        verify422.analyze(check,loc)
        result=verify.audit(check,'fake',422,root,loc,tuple(sc))
        assert result['comparisons']==440 and len(result['totals'])==11


def fake():
    p,view=booked()
    rules422.obtain(p,view)
    r=rules422.rules(p)
    i,j=map(int,np.column_stack(np.where(r['T'].signal))[0])
    ids,_,f,beta=p.fx[0]
    assert p.previous[0][i]<ids[i+1]<ids[i+2]
    beta[i,j]=1.
    f[i+1:i+5]=[-.02,.01,.01,.01]
    p.close[i+1:i+9,j,1]=p.goal[i,j]-1
    return p,r,i,j


def test_sign_switch_and_first_morning_no_hindsight():
    p,r,i,j=fake()
    def outcome():
        return [rules422.select(p,k,i,j)[0] for k in 'ABCT']
    assert outcome()==[1,4,8,8]
    ids,_,f,beta=p.fx[0]
    f[i+1]=.02
    assert outcome()==[8,8,4,8]
    f[i+1]=-.02
    f[i+2:i+5]=.0
    assert outcome()==[1,4,4,8]
    p.close[i+4,j,1]=np.nan
    assert outcome()==[1,8,8,8]
    p.close[i+2,j,1]=p.goal[i,j]
    assert outcome()==[1,2,2,2]
    ids[i+1]=p.previous[0][i]
    assert outcome()==[2,2,2,2]
    beta[i,j]=np.nan
    assert not rules422.update(p,i,j,0,1)[0]
    p.close[i+1,j,1]=p.goal[i,j]
    assert outcome()==[1,1,1,1]


@pytest.mark.parametrize('lag',[0,1])
def test_delayed_sale_independent_of_order_and_entry(lag):
    p,r,i,j=fake()
    h=p.entries["T"][i,j]
    p.open[i,j,h+1]=p.open[i,j,h]
    def execute():
        books=rules422.trade(p,r,Scenario(delay=lag),rules422.GROUPS)
        return {k:x[(x['day']==i-p.first)&(x['j']==j)][0] for k,x in books.items()}
    for t in (1,8):
        p.present[i+t,j,8:52]=False
        p.open[i+t,j,8:52]=np.nan
    b=execute()
    assert b['U']['sell']==106 and b['T']['sell']==484
    assert b['A']['due']==62 and b['T']['due']==440
    assert b['U']['q']==b['A']['q']==b['T']['q']>0
    decision=rules422.terms(p,b['T'])
    p.close[i+2,j,1]=p.goal[i,j]*2
    p.open[i+1,j,52]=101.
    c=execute()
    assert decision and rules422.terms(p,c['T'])
    assert c['T']['due']==116 and c['A']['due']==62
    assert c['T']['posted']==b['T']['posted']
    p.present[i+1,j,52]=False
    p.open[i+1,j,52]=np.nan
    assert rules422.terms(p,b['T'])
    with pytest.raises(ValueError,match='missing sale'):
        execute()


def test_only_outcome_changes_on_future_payout():
    p,r,i,j=fake()
    b,a=rules422.prepare(p)
    p.open[i+1,j,8]*=1.1
    after,panel=rules422.prepare(p)
    assert a[0][0].x==panel[0][0].x and a[0][0].z==panel[0][0].z
    assert a[0][0].gross!=panel[0][0].gross and a[0][0].quote==a[0][0].fee==0
    assert np.array_equal(b['q'],after['q'])
