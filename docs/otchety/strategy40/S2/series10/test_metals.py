"""Simultaneous evening labels, hypothetical next-day publication and morning orders."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import study,stable,rules423,verify423,parallel,verify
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
    assert sheet(423)==(FOLDER/'VIEWS423.csv').read_text()
    a=list(rows(423).values())
    assert len(a)==803 and sum(v[0]=='screen' for v in a)==88
    assert sum(v[4]=='primary' for v in a)==3


from decimal import Decimal
from dataclasses import replace
from series10.access import clock_for
from series10 import metal
from series10.fictitious import make


def invented():
    p,_=sample()
    rng=np.random.default_rng(42)
    rows=[(d,*[Decimal(str(x)) for x in v]) for d,v in zip(p.calendar.date,rng.uniform(58,62,(len(p.calendar),5)))]
    clock,_=clock_for(423)
    return p,clock.levels(rows)


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.commodity import gross_check
    p,view=invented()
    rules423.obtain(p,view)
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
        stable.run(p,loc,423)
        module=enriched(rules423)
        sc,attr,spec=parallel.collect([parallel.calculate(p,423,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,423)
        result=dict(number=423,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify423.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(423,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==803 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES423.csv' in appendix(423,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify423.reconstruct(check,other)
        verify423.analyze(check,loc)
        result=verify.audit(check,'fake',423,root,loc,tuple(sc))
        assert result['comparisons']==528 and len(result['totals'])==11


def test_two_supports_and_no_predicted_change_on_missing_values():
    history=list(make('external'))[::8]
    panel={}
    for lag in (0,1):
        panel[lag]=[]
        for i,r in enumerate(history):
            flag=(i+lag)%4!=0
            panel[lag].append(replace(r,x=(*r.x,float(flag)),z=r.z if flag else (0.,)))
    stats,forecasts,folds,_=stable.estimate(panel)
    first=next(v for v in folds if v['used'])
    assert first['dates']==40 and first['rows']>=60
    assert min(min(a,b) for a,b in first['observed'])>=20
    assert all(v['missing_pre']['JQ']['mse_gain']==0 for v in stats.values())
    short={k:v[:-8] for k,v in panel.items()}
    for k,data in stable.estimate(short)[1].items():
        assert data==forecasts[k][:len(data)]
    panel[0][0]=replace(panel[0][0],z=(.1,))
    with pytest.raises(AssertionError):
        stable.estimate(panel)


def test_partial_history_and_rank():
    f=np.linspace(-.01,.01,130)
    m=.01+2*f+np.sin(np.arange(130))*.03
    response=(f+3*m)[:,None]
    fit=metal.fit(f,m,response)
    assert np.isnan(fit[59]).all() and abs(fit[60,0,3]-3)<1.e-10
    response[60:]+=100
    assert np.array_equal(fit[60],metal.fit(f,m,response)[60])
    assert np.isnan(metal.fit(f,2*f+.1,response)[60,0,3])


@pytest.mark.parametrize('lag',[0,1])
def test_award_and_early_decision_do_not_see_opening(lag):
    p,view=invented()
    rules423.obtain(p,view)
    r,h=rules423.source(p)
    i,j=map(int,np.column_stack(np.where(r.signal))[0])
    assert p.strong[i,j]
    ids,_,_,f,_,codes,fit=p.metal[0]
    f[i]=0.
    codes[i]=-.01
    fit[i,j]=[0.,0.,0.,1.]
    p.close[i,j,45]=p.goal[i,j]
    def trial():
        rules=rules423.choices(p,r,h)
        b=mixed(p,rules,Scenario(delay=lag),rules423.GROUPS)
        return {k:x[(x['day']==i-p.first)&(x['j']==j)][0] for k,x in b.items()}
    p.open[i,j,h[i,j]+lag]=p.close[i,j,h[i,j]-1]
    a=trial()
    assert a['C']['sell']==50+lag and a['T']['sell']==224
    assert a['A']['status']=='filter' and a['B']['q']==a['T']['q']>0
    p.present[i,j,50:53]=False
    p.open[i,j,50:53]=np.nan
    b=trial()
    assert b['C']['early_miss'] and b['C']['posted']==a['C']['posted']
    assert b['C']['sell']==224
    p.strong[i,j]=False
    p.weak[i,j]=True
    codes[i]=.01
    a=trial()
    assert not a['T']['q'] and a['B']['q']
    codes[i]=0.
    assert metal.fields(p,i,j,0)[0][-1]==1 and not trial()['B']['q']
    ids[i]=0
    assert metal.fields(p,i,j,0)[0][-1]==0 and not any(metal.fields(p,i,j,0)[1])


def test_pinned_stable_modules():
    from series10.channel import sources
    names=sources(423)
    assert 'METALS.md' in names and '../../science/sources/stable_observed.py' in names


def test_three_roles_require_identical_code(monkeypatch):
    from series10 import channel as br
    from series10.access import stamp
    from series10.test_access import Fake
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS423.csv').write_text(sheet(423))
        (repo/'RESULTS.csv').write_text('round\n1\n2\n3\n4\n5\n')
        log=repo/'journal.jsonl'
        state={'method':'original'}
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',log),('signatures',lambda f:state.copy()),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS423.csv'])]:
            monkeypatch.setattr(br,name,value)
        fake=Fake()
        monkeypatch.setattr(br,'clock_for',lambda n:(fake,{'metals':fake.spec('metals')}))
        monkeypatch.setattr(br,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with br.attempt(423,'screen','s423fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        state['method']='altered'
        original=stamp(log)
        with pytest.raises(ValueError):
            with br.attempt(423,'run','r423other'):
                raise AssertionError('must stop before opening')
        assert stamp(log)==original and fake.calls==1
        state['method']='original'
        with br.attempt(423,'run','r423fake') as (output,views,prior):
            assert prior['screen']==root/'s423fake'
            (output/'summary').write_text('invented')
        with br.attempt(423,'audit','v423fake','r423fake') as (output,views,prior):
            assert prior==dict(screen=root/'s423fake',run=root/'r423fake')
        assert fake.calls==3


def test_live_shape_prequential_calendar_without_market_files():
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
        stable.run(p,root,423)
        assert len(json.loads((root/'t.json').read_text()))>0
        check,other=scenario()
        verify423.reconstruct(check,other)
        verify423.analyze(check,root)
