"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import rebalance_model as support,rules433,verify433,parallel,verify
from series10.test_fx import sample
from series10.rebalance_views import rows,sheet
from series10.rebalance_views import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(433)==(FOLDER/'VIEWS433.csv').read_text()
    a=list(rows(433).values())
    assert len(a)==1733 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from datetime import date,timedelta
from series10 import access


def invented():
    p,_=sample()
    p.first=55
    p.days=p.calendar[p.first:]
    p.split=(p.days.year<2019).sum()
    p.rf=np.full(len(p.days),.0001)
    p.close[56:134:2,0,44]=99.8
    p.close[57:135:2,1,44]=99.7
    p.close[56:134,2:15,44]=99.96
    clock,pins=access.clock_for(433)
    assert list(pins)==['index']
    return p,clock.events([(date(2018,10,26),date(2018,12,14),('А ао',),()),
                           (date(2019,1,1),date(2019,3,15),('Группа ЛСР ао','Иное'),('Мечел ап','Я аб'))])


def test_all_response_books_and_rebalance_deliveries(monkeypatch):
    from series10.rebalance_cycle import gross_check
    p,view=invented()
    rules433.obtain(p,view)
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
        support.run(p,loc,433)
        module=enriched(rules433)
        sc,attr,spec=parallel.collect([parallel.calculate(p,433,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,433)
        result=dict(number=433,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify433.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        assert pre['comparisons']['t']['pre'] or pre['comparisons']['t']['post']
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(433,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1733 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES433.csv' in appendix(433,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify433.reconstruct(check,other)
        verify433.analyze(check,loc)
        result=verify.audit(check,'fake',433,root,loc,tuple(sc))
        assert result['comparisons']==880 and len(result['totals'])==11


def fixed(up=('X','Y'),down=('Z',),pub=date(2019,1,1)):
    p,_=invented()
    p.open[:]=p.close[:]=100.
    p.market[:]=100.
    i=p.calendar.get_loc('2019-01-05')
    p.close[i,0,44]=99.7
    p.close[i,1:11,44]=99.8
    clock,_=access.clock_for(433)
    view=clock.events([(pub,date(2019,1,9),up,down)])
    rules433.obtain(p,view)
    verify433.reconstruct(p,view)
    for lag in (0,1):
        for d in range(len(p.calendar)):
            assert p.band[lag][d]==p.labels[d,lag]
            assert tuple(p.reg[lag][d])==p.sched[d,lag]
    return p,i


def launch(p,delay=0):
    rules=rules433.rules(p)
    return {k:x[0] for k,x in mixed(p,rules,Scenario(delay=delay),rules433.GROUPS).items()}


@pytest.mark.parametrize('up,down,code,a,r',[
    ((),(),'empty',0,0),
    (('Ме-чел ап','MECHEL ORD'),('Л. С. Р.', 'L-SR'),'cleaned',0,0),
    (('Иное',),('Мечел ао',),'add',1,0),
    (('Группа ЛСР ао',),('Другое',),'remove',0,1),
    (('А','Б'),('Д',),'more',2,1),
    (('А',),('Д','Б'),'less',1,2),
    (('А','LSR ао'),('Д','ПАО «Ме Чел»'),'both',1,1)])
def test_release_boundaries_and_masked_zeros(up,down,code,a,r):
    p,i=fixed(up,down,date(2019,1,4))
    assert p.band[0][i-1]==p.band[1][i]=='unknown'
    assert p.band[0][i]==p.band[1][i+1]==code
    assert p.band[0][i+4]==p.band[1][i+4]=='effective'
    assert all(p.band[q][i+5]=='unknown' for q in (0,1))
    book,rows=rules433.prepare(p)
    first,late=(rows[k][0] for k in (0,1))
    assert first.x[-1] and not late.x[-1] and first.x[-2]==4
    assert first.z==(int(a+r>0),a,r) and not any(late.z)
    assert all(p.reg[k][i+4,0]==0 for k in (0,1))
    trade=launch(p)
    assert all(np.array_equal(trade[k],trade['T']) for k in 'LMN')
    assert bool(trade['A']['q'])==(a<=r)
    assert bool(trade['H']['q'])==bool(a+r)
    assert bool(trade['C']['sell']==51)==bool(a*r)


def test_overlapping_announcements_and_same_issue_are_invalid():
    from series10.reshuffle import clock
    p,_=invented()
    shared,_=access.clock_for(433)
    for pub,e in [(date(2019,1,3),date(2019,6,9)),(date(2019,1,2),date(2019,3,9)),
                  (date(2019,1,2),date(2019,6,9))]:
        view=shared.events([(date(2019,1,2),date(2019,3,5),(),()),(pub,e,(),())])
        with pytest.raises((AssertionError,ValueError)):
            clock(p.calendar.date,view,0)


@pytest.mark.parametrize('delay',[0,1])
def test_unchanged_order_and_missing_early_sale(delay):
    p,i=fixed()
    trade=launch(p,delay)
    assert trade['A']['status']=='filter' and trade['B']['q']>0
    assert trade['C']['buy']==45+delay and trade['C']['sell']==51+delay
    assert trade['T']['sell']==62+delay and not trade['C']['next_net']
    p.open[i,0,51]=np.nan
    p.present[i,0,51]=False
    assert launch(p,delay)['C']['sell']==52
    p.open[i,0,52]=np.nan
    p.present[i,0,52]=False
    b=launch(p,delay)
    assert b['C']['early_miss'] and b['C']['sell']==62+delay
    assert b['C']['q']==trade['C']['q']
    p.open[i,0,45+delay]=np.nan
    p.present[i,0,45+delay]=False
    p.close[i+1,0,44]=99.
    p.close[i+1,1,44]=99.8
    c=launch(p,delay)
    assert c['C']['posted']==trade['C']['posted'] and c['C']['status']=='no_open'
    assert not c['C']['q'] and not c['C']['early_due'] and not c['C']['next_net']
    assert np.where(rules433.source(p).signal[i+1])[0].tolist()==[1]


def test_breadth_and_median_boundaries():
    p,i=fixed()
    p.close[i,1:11,44]=100.
    p.close[i,1:9,44]=100.*np.exp(-.0014)
    p.present[i,12:,43]=False
    assert not launch(p)['A']['q'] and p.info[i,0][-3:-1]==(True,True)
    p.close[i,1:9,44]=100.*np.exp(-.0004)
    assert launch(p)['A']['q'] and p.info[i,0][-3:-1]==(True,False)
    p.close[i,8,44]=100.
    assert not launch(p)['T']['q'] and p.info[i,0][-3:-1]==(False,False)
    p.close[i,8,44]=99.9
    p.present[i,11,43]=False
    assert not launch(p)['T']['q'] and p.info[i,0][1]==11


def test_b_requires_separate_known_negative_peer():
    p,i=fixed((),('XX',))
    p.close[i,:,44]=100.
    p.close[i,14,44]=100.*np.exp(-.0019)
    p.close[i,16,44]=100.*np.exp(-.0005)
    books=launch(p)
    assert books['B']['q'] and not books['T']['q']
    assert np.allclose(p.info[i,14][4],-.0005)
    p.close[i,16,44]=100.
    assert not launch(p)['B']['q'] and not p.info[i,14][5]
    p.present[i,16,42]=False
    assert not launch(p)['B']['q'] and p.info[i,14][5]
    p.close[i,14,44]=100.
    p.close[i,2,44]=99.7
    p.close[i,3,44]=p.close[i,11,44]=99.9
    assert launch(p)['B']['q'] and p.info[i,2][-1]
    p.present[i,3,43]=False
    assert not launch(p)['B']['q'] and p.info[i,2][5]


def test_purge_all_observations_of_current_release_and_mutate_future():
    from dataclasses import replace
    p,view=invented()
    rules433.obtain(p,view)
    book,rows=rules433.prepare(p)
    _,before,folds,_,weights=support.estimate_all(p,rows)
    assert any(g['purged']>0 and g['used'] for g in folds)
    for g in folds:
        assert all(not set(g['blocked'])&set(known) for known in g['train_sources'])
    first=date(2019,1,1)
    altered={lag:[replace(r,gross=r.gross+200) if r.day>first and r.fill else r for r in group]
             for lag,group in rows.items()}
    _,after,other,_,new_weights=support.estimate_all(p,altered)
    assert before==after and other==folds and weights==new_weights
    assert any(a.gross!=b.gross for a,b in zip(rows[0],altered[0]))
