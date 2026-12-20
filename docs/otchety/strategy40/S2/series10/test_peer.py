"""Artificial past calendar, no real file reads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import leaders,rules419,verify419,models,parallel,verify
from series10.test_fx import sample
from series10.listings import rows,sheet
from series10.outputs import outcomes,appendix
from series10.runner import gross_check
from series10.access import FOLDER
from k12dev import NAMES,TEMP,sha,write
from series04.test_holds import Scenario
from series04.longbook import order
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(419)==(FOLDER/'VIEWS419.csv').read_text()
    a=list(rows(419).values())
    assert len(a)==836 and sum(v[0]=='screen' for v in a)==88
    assert sum(v[4]=='primary' for v in a)==3


def peer_sample():
    p,view=sample()
    for j in range(len(NAMES)):
        p.volume[:,j,:]*=j+1
    return p,view


def test_month_boundary_minimum_and_no_future_replacement():
    p,view=peer_sample()
    j,l,w=[NAMES.index(a) for a in ('HYDR','OGKB','RTKM')]
    i=int(np.flatnonzero(p.calendar.day==1)[-1])
    before=leaders.calendar(p)[i]
    assert before[j][:2]==(l,w)
    p.volume[i:,j,:]=1e10
    assert leaders.calendar(p)[i]==before
    p.volume[i-10:i,l,:]=np.nan
    assert j in leaders.calendar(p)[i]
    p.volume[i-31:i-20,l,:]=np.nan
    assert j in leaders.calendar(p)[i]
    p.volume[i-20,l,:]=np.nan
    assert j not in leaders.calendar(p)[i]
    p.volume[i-31:i-19,l,:]=1e6
    pair=leaders.select(p,leaders.calendar(p),i,j,10)
    assert pair is not None
    p.present[i,l,9]=False
    assert leaders.select(p,leaders.calendar(p),i,j,10) is None


@pytest.mark.parametrize('lag',[0,1])
def test_precedence_and_no_update(lag):
    p,view=peer_sample()
    rules419.obtain(p,view)
    i,j,l,w=120,2,11,15
    a=np.zeros(p.close.shape[:2],bool)
    a[i,j]=True
    p.fx={n:(np.ones(len(a),int),np.ones(len(a)),np.full(len(a),.01),np.ones(a.shape)) for n in (0,1)}
    e=order(p,np.full(a.shape,-.02),np.ones(a.shape),a,224)
    leaders_by_day=[{j:(l,w,.1,.2)}]*len(a)
    def trial():
        r=rules419.setup(p,e,np.full(a.shape,10),leaders_by_day)
        return mixed(p,r,Scenario(delay=lag),rules419.GROUPS)
    p.open[i,j,10:12]=96.
    p.close[i,j,9]=96.
    p.close[i,l,9]=99.
    p.close[i,w,9]=99.
    p.close[i,l,15]=100.
    p.close[i,j,15]=99.
    p.fx[0][3][i,j]=-.5
    p.fx[0][3][i,l]=-1.
    p.fx[0][3][i,w]=0.
    b=trial()
    assert b['A'][0]['q'] and b['B'][0]['status']=='filter' and b['W'][0]['status']=='filter'
    assert b['C'][0]['sell']==224 and b['V'][0]['sell']==62
    p.fx[0][3][i,l]=-.5
    equal=trial()
    assert equal['A'][0]['status']=='filter' and equal['B'][0]['q'] and equal['C'][0]['sell']==224
    p.fx[0][3][i,l]=0.
    early=trial()
    assert early['C'][0]['sell']==62
    p.close[i,l,15]=np.nan
    assert trial()['C'][0]['sell']==224
    p.close[i,l,15]=100.
    p.fx[0][0][i]=0
    absent=trial()
    for k in 'ABCWXY':
        assert np.array_equal(absent[k],absent['T'])
    p.fx[0][0][i]=1
    p.open[i,j,10+lag]=110.
    denied=trial()['C'][0]
    assert denied['status']=='guard' and not denied['q'] and denied['sell']==-1


def test_all_peer_books_and_both_deliveries(monkeypatch):
    from series10.runner import gross_check
    p,view=peer_sample()
    rules419.obtain(p,view)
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
        models.run(p,loc,419)
        module=enriched(rules419)
        sc,attr,spec=parallel.collect([parallel.calculate(p,419,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,419)
        result=dict(number=419,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify419.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(419,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==836 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES419.csv' in appendix(419,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=peer_sample()
        verify419.reconstruct(check,other)
        verify419.analyze(check,loc)
        result=verify.audit(check,'fake',419,root,loc,tuple(sc))
        assert result['comparisons']==528 and len(result['totals'])==11


def test_access_requires_identical_code(monkeypatch):
    from series10 import borrowing as br
    from series10.access import stamp
    from series10.test_access import Fake
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS419.csv').write_text(sheet(419))
        (repo/'RESULTS.csv').write_text('round\n1\n')
        log=repo/'journal.jsonl'
        state={'method':'original'}
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',log),('signatures',lambda f:state.copy()),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS419.csv'])]:
            monkeypatch.setattr(br,name,value)
        fake=Fake()
        monkeypatch.setattr(br,'clock_for',lambda n:(fake,{'usd':fake.spec('usd')}))
        monkeypatch.setattr(br,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with br.attempt(419,'screen','s419fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        state['method']='altered'
        original=stamp(log)
        with pytest.raises(ValueError):
            with br.attempt(419,'run','r419other'):
                raise AssertionError('must stop before opening')
        assert stamp(log)==original and fake.calls==1
        state['method']='original'
        with br.attempt(419,'run','r419fake') as (output,views,prior):
            assert prior['screen']==root/'s419fake'
            (output/'summary').write_text('invented')
        with br.attempt(419,'audit','v419fake','r419fake') as (output,views,prior):
            assert prior==dict(screen=root/'s419fake',run=root/'r419fake')
        assert fake.calls==3
