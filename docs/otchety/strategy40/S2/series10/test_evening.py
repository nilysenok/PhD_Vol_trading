"""Simultaneous evening labels, hypothetical next-day publication and morning orders."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import study,rules420,verify420,parallel,verify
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
    assert sheet(420)==(FOLDER/'VIEWS420.csv').read_text()
    a=list(rows(420).values())
    assert len(a)==659 and sum(v[0]=='screen' for v in a)==76
    assert sum(v[4]=='primary' for v in a)==3


def evening():
    p,view=sample()
    for i in range(96,133,6):
        p.close[i,:3,45]=90.
    p.close[:,:,1]=100.
    p.close[:,:,7]=100.
    return p,view


@pytest.mark.parametrize('delay',[0,1])
def test_wait_changes_only_later_hour(delay):
    p,view=evening()
    src=rules420.source(p)
    i,j=97,0
    assert src.signal[i,j] and not src.signal[i+1:i+5,j].any()
    p.fx={n:(np.ones(len(p.calendar),int),np.ones(len(p.calendar),int),
             np.full(len(p.calendar),-.01),np.ones(src.signal.shape)) for n in (0,1)}
    def trial():
        rules=rules420.setup(p,src)
        books=mixed(p,rules,Scenario(delay=delay),rules420.GROUPS)
        return {k:x[(x['day']==i-p.first)&(x['j']==j)][0] for k,x in books.items()}
    a=trial()
    assert a['A']['status']=='filter' and a['B']['status']=='filter'
    assert a['C']['buy']==2+delay and a['C']['due']==62
    assert a['U']['buy']==8+delay and a['U']['due']==224
    p.close[i,j,7]=99.
    p.open[i,j,8+delay]=99.49
    b=trial()
    assert b['B']['buy']==8+delay and b['B']['q'] and b['B']['guard']==99.495
    assert b['T']['posted']==a['T']['posted'] and b['C']['posted']==a['C']['posted']
    p.open[i,j,8+delay]=99.50
    assert trial()['B']['status']=='guard'
    p.close[i,j,7]=np.nan
    assert trial()['B']['status']=='filter'
    p.fx[0][2][i]=0.
    zero=trial()
    assert zero['A']['status']=='filter' and zero['B']['buy']==2+delay and zero['C']['due']==62
    p.fx[0][0][i]=0
    missing=trial()
    for k in 'ABC':
        assert np.array_equal(missing[k],missing['T'])
    p.fx[0][0][i]=1
    p.fx[0][2][i]=.01
    p.close[i,j,1]=np.nan
    assert all(trial()[k]['status']=='filter' for k in 'ABC')


def test_morning_inputs_do_not_depend_on_any_execution():
    p,view=evening()
    a=rules420.source(p)
    i,j=97,0
    before=rules420.known(p,i,j,a)
    p.close[i:,:,2:]=400.
    p.market[i:,2:]=400.
    p.volume[i:,:,2:]=0
    b=rules420.source(p)
    assert b.signal[i,j] and before==rules420.known(p,i,j,b)


def test_all_morning_books_and_both_deliveries(monkeypatch):
    from series10.runner import gross_check
    p,view=evening()
    rules420.obtain(p,view)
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
        study.run(p,loc,420)
        module=enriched(rules420)
        sc,attr,spec=parallel.collect([parallel.calculate(p,420,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,420)
        result=dict(number=420,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify420.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(420,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==659 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES420.csv' in appendix(420,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=evening()
        verify420.reconstruct(check,other)
        verify420.analyze(check,loc)
        result=verify.audit(check,'fake',420,root,loc,tuple(sc))
        assert result['comparisons']==396 and len(result['totals'])==11


def test_access_requires_identical_code(monkeypatch):
    from series10 import session as br
    from series10.access import stamp
    from series10.test_access import Fake
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS420.csv').write_text(sheet(420))
        (repo/'RESULTS.csv').write_text('round\n1\n2\n')
        log=repo/'journal.jsonl'
        state={'method':'original'}
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',log),('signatures',lambda f:state.copy()),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS420.csv'])]:
            monkeypatch.setattr(br,name,value)
        fake=Fake()
        monkeypatch.setattr(br,'clock_for',lambda n:(fake,{'usd':fake.spec('usd')}))
        monkeypatch.setattr(br,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with br.attempt(420,'screen','s420fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        state['method']='altered'
        original=stamp(log)
        with pytest.raises(ValueError):
            with br.attempt(420,'run','r420other'):
                raise AssertionError('must stop before opening')
        assert stamp(log)==original and fake.calls==1
        state['method']='original'
        with br.attempt(420,'run','r420fake') as (output,views,prior):
            assert prior['screen']==root/'s420fake'
            (output/'summary').write_text('invented')
        with br.attempt(420,'audit','v420fake','r420fake') as (output,views,prior):
            assert prior==dict(screen=root/'s420fake',run=root/'r420fake')
        assert fake.calls==3


def test_cutoff_mark_is_not_an_order_date():
    p,view=evening()
    i=p.first+p.split
    assert p.calendar[i].year==2019 and p.calendar[i-1].year==2018
    p.close[i-10:i-1,9,45]=100.
    p.close[i-1,9,45]=80.
    p.close[i,9,45]=50.
    r=rules420.source(p)
    assert r.signal[i,9] and r.reference[i,9]==80.
    assert not r.signal[i+1,9]
    off=p.market[i-1,45,3]
    p.market[i-1,45,3]=np.nan
    assert not rules420.source(p).signal[i,9]
    p.market[i-1,45,3]=off
    p.fx={k:(np.zeros(len(p.calendar),int),)*4 for k in (0,1)}
    q=rules420.setup(p,r)
    b=mixed(p,q,Scenario(),rules420.GROUPS)['T']
    row,=b[(b['day']==p.split)&(b['j']==9)]
    assert row['buy']==2 and row['sell']==224
