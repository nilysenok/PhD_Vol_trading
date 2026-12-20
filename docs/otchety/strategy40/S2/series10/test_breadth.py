"""Simultaneous evening labels, hypothetical next-day publication and morning orders."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import study,rules421,verify421,parallel,verify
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
    assert sheet(421)==(FOLDER/'VIEWS421.csv').read_text()
    a=list(rows(421).values())
    assert len(a)==671 and sum(v[0]=='screen' for v in a)==88
    assert sum(v[4]=='primary' for v in a)==3


def evening():
    p,view=sample()
    for i in range(96,133,6):
        p.close[i,:,45]=90.
    p.close[:,:,1]=100.
    p.close[:,:,7]=100.
    return p,view


def test_all_breadth_books_and_both_deliveries(monkeypatch):
    from series10.runner import gross_check
    p,view=evening()
    rules421.obtain(p,view)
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
        study.run(p,loc,421)
        module=enriched(rules421)
        sc,attr,spec=parallel.collect([parallel.calculate(p,421,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,421)
        result=dict(number=421,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify421.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(421,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==671 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES421.csv' in appendix(421,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=evening()
        verify421.reconstruct(check,other)
        verify421.analyze(check,loc)
        result=verify.audit(check,'fake',421,root,loc,tuple(sc))
        assert result['comparisons']==396 and len(result['totals'])==11


def test_mass_and_minimum_width():
    base=np.ones(17)
    b=base.copy()
    groups=rules421.GROUP_IDS
    members=set(sum(groups,[]))
    rest=[j for j in range(17) if j not in members]
    b[groups[0]+groups[1][:2]+groups[2][:2]+rest[:2]]=0.9
    assert not rules421.breadth(base,b)[1]
    b[rest[2]]=0.8
    assert rules421.breadth(base,b)[1]
    b[groups[0][0]]=1.
    b[rest[3]]=.9
    assert not rules421.breadth(base,b)[1]
    b[groups[0][0]]=.7
    b[rest[4]]=np.nan
    assert rules421.breadth(base,b)==((-1.,)*5,False)


@pytest.mark.parametrize('delay',[0,1])
def test_three_competing_rights(delay):
    p,view=evening()
    src=rules421.source(p)
    i=97
    src.signal[:]=False
    src.signal[i,:3]=True
    src.shock[i,:3]=[-.03,-.02,-.01]
    p.fx={n:(np.ones(len(p.calendar),int),np.ones(len(p.calendar),int),
             np.full(len(p.calendar),.01),np.ones(src.signal.shape)) for n in (0,1)}
    p.fx[0][3][i,:3]=[-1.,0.,1.]
    def picks():
        choices=rules421.priority(p,src)
        return {key:list(np.flatnonzero(row[i])) for key,row in choices.items()}
    rights=picks()
    assert [rights[k] for k in 'TABCV']==[[0,1],[1],[2],[1,2],[1,2]]
    assert rights['N']==[0,1]
    p.open[i,2,2+delay]=120.
    p.volume[i,:,2:]=0
    assert picks()==rights
    rules=rules421.install(p,src,dict.fromkeys(rules421.BOOKS,2),rules421.priority(p,src))
    books=mixed(p,rules,Scenario(delay=delay),rules421.GROUPS)
    assert books['C']['status'].tolist()==['filter','carry','guard']
    assert books['C']['posted'][2]==books['B']['posted'][2]>0
    p.fx[0][3][i,0]=np.nan
    assert all(picks()[k]==[0,1] for k in 'ABC')
    p.fx[0][3][i,0]=1.
    p.fx[0][2][i]=0.
    assert picks()['B']==[] and picks()['C']==[0,1]
    assert p.regressors[i,2,0][1]==(1.,0.,0.,0.)
    p.fx[0][0][i]=0
    assert all(picks()[k]==[0,1] for k in 'ABC')
    assert p.regressors[i,2,0][1]==(0.,)*4
