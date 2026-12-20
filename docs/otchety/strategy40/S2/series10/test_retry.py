from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import numpy as np
import pytest
from series10 import retry_forecast,retry_session,rules423,verify423
from series10.retry_views import rows,sheet,extend
from series10.study import rows as original
from series10.test_metals import invented
from k12dev import TEMP,sha


def test_three_roles_require_identical_code(monkeypatch):
    from series10 import retry_session as br
    from series10.access import stamp
    from series10.test_access import Fake
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS423b.csv').write_text(sheet(423))
        (repo/'RESULTS.csv').write_text('round\n1\n2\n3\n4\n5\n')
        log=repo/'journal.jsonl'
        state={'method':'original'}
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',log),('signatures',lambda f:state.copy()),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS423b.csv'])]:
            monkeypatch.setattr(br,name,value)
        fake=Fake()
        records=[dict(state='START',number=423,role='screen',id='s423a',code={'VIEWS423b.csv':'abc'},inputs={},
                      external={'metals':fake.spec('metals')}),dict(state='ERROR',id='s423a')]
        state={'VIEWS423b.csv':'abc'}
        log.write_text(''.join(json.dumps(a)+'\n' for a in records))
        monkeypatch.setattr(br,'clock_for',lambda n:(fake,{'metals':fake.spec('metals')}))
        monkeypatch.setattr(br,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with br.attempt(423,'screen','s423fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        state['VIEWS423b.csv']='altered'
        original=stamp(log)
        with pytest.raises(ValueError):
            with br.attempt(423,'run','r423other'):
                raise AssertionError('must stop before opening')
        assert stamp(log)==original and fake.calls==1
        state['VIEWS423b.csv']='abc'
        with br.attempt(423,'run','r423fake') as (output,views,prior):
            assert prior['screen']==root/'s423fake'
            (output/'summary').write_text('invented')
        with br.attempt(423,'audit','v423fake','r423fake') as (output,views,prior):
            assert prior==dict(screen=root/'s423fake',run=root/'r423fake')
        assert fake.calls==3


def test_prefix_and_new_solver(monkeypatch):
    def scenario():
        p,view=invented()
        p.first=62
        p.days=p.calendar[p.first:]
        p.split=(p.days.year<2019).sum()
        p.rf=np.full(len(p.days),.0001)
        for t in range(63,135):
            j=8+t%9
            p.close[t,j,9]=94.
            p.open[t,j,10]=94.
        return p,view
    p,view=scenario()
    rules423.obtain(p,view)
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        with pytest.raises(AssertionError):
            retry_forecast.run(p,root,423)
        assert not (root/'screen.json').exists()
        monkeypatch.setattr(retry_forecast,'PREFIX',sha(root/'opportunities.npz'))
        retry_forecast.run(p,root,423)
        assert len(json.loads((root/'t.json').read_text()))>0
        check,other=scenario()
        verify423.reconstruct(check,other)
        retry_forecast.analyze(check,root)


def test_preserve_failed_slots_and_inputs():
    from series10.access import LOG,FOLDER,signatures
    code=next(r for r in map(json.loads,LOG.read_text().splitlines()) if r['id']=='s423a')['code']
    assert len(code)==147 and set(code)<=set(retry_session.sources(423)) and code==signatures(code)
    assert sheet(423)==(FOLDER/'VIEWS423b.csv').read_text()
    ordinary='id,attempt,before_2019,since_2019,joint_sign,p_raw,p_upper,family\n'
    for k,v in original(423).items():
        ordinary+=f"{k},fake,1,1,positive,,1,{v[-1]}\n"
    actual=list(csv.DictReader(extend(423,ordinary).splitlines()))
    assert [r['id'] for r in actual]==list(rows(423))
    assert len(actual)==891 and all(r['attempt']=='s423a' for r in actual[:88])
    assert all(r['joint_sign']=='incomplete' and float(r['p_upper'])==1. for r in actual[:88])
    assert all('.v2.screen.' in r['id'] for r in actual[88:176])
    assert sum(r['family']=='primary' for r in actual)==3
