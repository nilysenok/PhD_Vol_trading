"""Simultaneous evening labels, hypothetical next-day publication and morning orders."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import support,rules424,verify424,parallel,verify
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
    assert sheet(424)==(FOLDER/'VIEWS424.csv').read_text()
    a=list(rows(424).values())
    assert len(a)==968 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from series10.test_metals import invented
from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.commodity import gross_check
    p,view=invented()
    rules424.obtain(p,view)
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
        support.run(p,loc,424)
        module=enriched(rules424)
        sc,attr,spec=parallel.collect([parallel.calculate(p,424,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,424)
        result=dict(number=424,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify424.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(424,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==968 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES424.csv' in appendix(424,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify424.reconstruct(check,other)
        verify424.analyze(check,loc)
        result=verify.audit(check,'fake',424,root,loc,tuple(sc))
        assert result['comparisons']==528 and len(result['totals'])==11


def test_pinned_stable_modules():
    from series10.gate import sources
    names=sources(424)
    assert 'METALS.md' in names and '../../science/sources/stable_observed.py' in names


def test_three_roles_require_identical_code(monkeypatch):
    from series10 import gate as br
    from series10.access import stamp
    from series10.test_access import Fake
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        repo=root/'test'
        repo.mkdir()
        (repo/'VIEWS424.csv').write_text(sheet(424))
        (repo/'RESULTS.csv').write_text('round\n1\n2\n3\n4\n5\n6\n')
        log=repo/'journal.jsonl'
        state={'method':'original'}
        for name,value in [('FOLDER',repo),('TEMP',root),('LOG',log),('signatures',lambda f:state.copy()),
                           ('DEVELOPMENT',{}),('sources',lambda _:['VIEWS424.csv'])]:
            monkeypatch.setattr(br,name,value)
        fake=Fake()
        monkeypatch.setattr(br,'clock_for',lambda n:(fake,{'metals':fake.spec('metals')}))
        monkeypatch.setattr(br,'subprocess',SimpleNamespace(DEVNULL=None,run=lambda *args,**kw:SimpleNamespace(returncode=0)))
        with br.attempt(424,'screen','s424fake') as (output,views,prior):
            assert not prior
            (output/'prediction').write_text('invented')
        state['method']='altered'
        original=stamp(log)
        with pytest.raises(ValueError):
            with br.attempt(424,'run','r424other'):
                raise AssertionError('must stop before opening')
        assert stamp(log)==original and fake.calls==1
        state['method']='original'
        with br.attempt(424,'run','r424fake') as (output,views,prior):
            assert prior['screen']==root/'s424fake'
            (output/'summary').write_text('invented')
        with br.attempt(424,'audit','v424fake','r424fake') as (output,views,prior):
            assert prior==dict(screen=root/'s424fake',run=root/'r424fake')
        assert fake.calls==3



def test_deep_does_not_refit_and_requires_both_lags(monkeypatch):
    from series10.stable import CODES,c
    from series10.screen import metrics
    history=list(make('external'))[::4]
    panel={}
    for lag in (0,1):
        panel[lag]=[]
        for i,r in enumerate(history):
            flag=(i+lag)%4!=0
            panel[lag].append(replace(r,x=(*r.x,float(flag)),z=r.z if flag else (0.,)))
    original=support.original(panel)
    from copy import deepcopy
    seen=[]
    def replay(panels):
        seen.append(True)
        return deepcopy(original)
    monkeypatch.setattr(support,'original',replay)
    stats,forecasts,folds,ok=support.estimate(panel)
    assert seen==[True] and (forecasts,folds,ok)==original[1:]
    dates={f['day'] for f in folds if support.deep(f)}
    assert dates and len(dates)<sum(f['used'] for f in folds)
    for lag,name in enumerate(('t','late')):
        assert all(stats[name][k]==v for k,v in original[0][name].items())
        x={(r.day.isoformat(),r.symbol):r for r in panel[lag]}
        group=[]
        for d,j,*a in forecasts[name]:
            if d in dates:
                r=x[d,j]
                group.append((r,{k:c._score(r,v) for k,v in zip(CODES.values(),a)}))
        assert stats[name]['deep_pre']==metrics(group)
        assert not stats[name]['deep_post']
        assert stats[name]['deep_common_pre']['X']['n']<len(group)
    for a,b,yes in [(179,100,False),(250,79,False),(180,80,True)]:
        for i in (0,1):
            v=[(200,100)]*2
            v[i]=(a,b)
            assert support.deep(dict(observed=v,used=True))==yes


@pytest.mark.parametrize('lag',[0,1])
def test_composition_and_earliest_allowed_exit(lag):
    p,view=invented()
    rules424.obtain(p,view)
    r,h=rules424.source(p)
    i,j=map(int,np.column_stack(np.where(r.signal))[0])
    ids,_,_,f,_,codes,fit=p.metal[0]
    f[i]=0.
    fit[i,j]=[0.,0.,0.,1.]
    def case(v):
        codes[i]=v
        return rules424.composition(p,i,j,0)
    x=case(.01)
    y=case([-.02,.02,.02,.02])
    assert x[-1]=='same_ok' and y[-1]=='mix_ok' and np.allclose(x[1:3],y[1:3])
    assert case([-.00000000004,.02,.02,.02])[-1]=='same_ok'
    assert case([-.00000000006,.02,.02,.02])[-1]=='mix_ok'
    assert case([-.01,-.01,-.01,0])[-1]=='same_ok'
    assert case([-.01,-.01,-.01,-.01])[-1]=='same_loss'
    assert case(0.)[0][-1]==1 and not any(case(0.)[3])
    case([-.01,.01,.01,-.01])
    k=h[i,j]+lag
    p.open[i,j,k]=p.close[i,j,h[i,j]-1]
    p.close[i,j,k:51]=p.goal[i,j]-1
    p.close[i,j,k]=p.close[i,j,50]=p.goal[i,j]
    def trial():
        rules=rules424.choices(p,r,h)
        b=mixed(p,rules,Scenario(delay=lag),rules424.GROUPS)
        return {key:v[(v['day']==i-p.first)&(v['j']==j)][0] for key,v in b.items()}
    a=trial()
    assert a['C']['sell']==51+lag and a['T']['sell']==224
    assert a['A']['q']==a['B']['q']==a['T']['q']>0
    p.close[i,j,k+1]=p.goal[i,j]
    assert trial()['C']['sell']==k+2+lag
    p.close[i,j,k+1]-=1
    p.present[i,j,51:53]=False
    p.open[i,j,51:53]=np.nan
    b=trial()
    assert b['C']['early_miss'] and b['C']['posted']==a['C']['posted']
    assert b['C']['sell']==224
    case(.01)
    b=trial()
    assert not b['A']['q'] and b['B']['q'] and not b['C']['early_due'] and b['V']['early_due']
    fit[i,j,1]=.011
    b=trial()
    assert not b['B']['q'] and b['T']['q']
    ids[i]=0
    assert not any(case(.04)[3])
    assert all(v['q']==a['T']['q'] for key,v in trial().items() if key in 'ABCTUVW')
    p.open[i,j,k]=a['T']['guard']+.01
    denied=trial()['C']
    assert denied['status']=='guard' and denied['posted']==a['T']['posted']
    assert not denied['q'] and not denied['early_due'] and not any(denied['future_net'])
