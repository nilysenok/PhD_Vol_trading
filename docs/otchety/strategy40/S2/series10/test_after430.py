"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import after_model as support,rules430,verify430,parallel,verify
from series10.test_fx import sample
from series10.notice_views import rows,sheet
from series10.notice_views import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(430)==(FOLDER/'VIEWS430.csv').read_text()
    a=list(rows(430).values())
    assert len(a)==1430 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from datetime import date,timedelta
from series10 import after_model


def invented():
    p,_=sample()
    p.close[96:134:3,:4,3]=99.8
    p.close[96:134:3,:4,25]=99.7
    slots=[(d,d+timedelta(days=5)) for d in p.calendar.date[::5]]
    return p,lambda d:tuple(pair for pair in slots if pair[0]<d)

from series10.fictitious import make
from dataclasses import replace


def test_all_response_books_and_both_deliveries(monkeypatch):
    from series10.after_cycle import gross_check
    p,view=invented()
    rules430.obtain(p,view)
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
        support.run(p,loc,430)
        module=enriched(rules430)
        sc,attr,spec=parallel.collect([parallel.calculate(p,430,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,430)
        result=dict(number=430,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify430.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(430,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1430 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES430.csv' in appendix(430,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify430.reconstruct(check,other)
        verify430.analyze(check,loc)
        result=verify.audit(check,'fake',430,root,loc,tuple(sc))
        assert result['comparisons']==836 and len(result['totals'])==11


def fixed_session():
    p,_=invented()
    p.close[:]=p.open[:]=100.
    p.high[:]=p.low[:]=100.
    p.volume[:]=10000.
    i,j=100,rules430.NAMES.index('SBER')
    p.close[i,j,3]=99.8
    p.open[i,j,4]=99.8
    day=p.calendar[i].date()
    stamp=day-timedelta(days=5)
    rules430.obtain(p,lambda t:[] if t<=stamp else [(stamp,day)])
    return p,i,j


def launch(p,delay):
    rules=rules430.rules(p)
    return {k:x[0] for k,x in mixed(p,rules,Scenario(delay=delay),rules430.GROUPS).items()}


@pytest.mark.parametrize('delay',[0,1])
def test_wait_new_fall_after_complete_interval_and_no_retry(delay):
    p,i,j=fixed_session()
    p.close[i,j,28]=99.8
    b=launch(p,delay)
    assert b['A']['buy']==29+delay and b['A']['q']>0
    assert b['F']['buy']==b['H']['buy']==23+delay and b['T']['buy']==4+delay
    assert b['C']['buy']==26+delay and b['B']['sell']==45+delay
    p.close[i,j,31]=98.
    p.open[i,j,29+delay]=103.
    c=launch(p,delay)
    assert c['A']['buy']==29+delay and c['A']['status']=='guard'
    assert c['A']['posted']==b['A']['posted'] and c['A']['q']==0
    for key in 'TBFHC':
        assert np.array_equal(c[key],b[key])
    p.open[i,j,29+delay]=100.
    p.close[i,j,28]=100.
    p.close[i,j,31]=100.
    a=launch(p,delay)
    assert a['A']['status']=='filter' and not a['A']['posted'] and a['A']['buy']==32+delay
    assert rules430.fall(-.0014) and not rules430.fall(-.00139999994)


@pytest.mark.parametrize('delay',[0,1])
def test_drop_count_uses_full_frames_and_no_future_price(delay):
    p,i,j=fixed_session()
    ids=[k for k in range(17) if k!=j]
    p.market[i,25,3]=99.8
    p.close[i,ids[:8],25]=99.8
    assert launch(p,delay)['B']['sell']==45+delay
    p.close[i,ids[8],25]=99.8
    assert launch(p,delay)['B']['sell']==26+delay
    p.present[i,j,26+delay]=False
    p.open[i,j,26+delay]=p.close[i,j,26+delay]=np.nan
    b=launch(p,delay)
    assert b['B']['early_due']==26+delay and b['B']['sell']==27+delay
    p.present[i,ids[:9],24]=False
    p.open[i,ids[:9],24]=p.close[i,ids[:9],24]=np.nan
    assert launch(p,delay)['B']['sell']==45+delay
    p.present[i,ids[:9],24]=True
    p.open[i,ids[:9],24]=p.close[i,ids[:9],24]=100.
    p.market[i,24,3]=np.nan
    assert launch(p,delay)['B']['sell']==45+delay


def test_recovery_excludes_own_group_and_keeps_first_selected_slot():
    p,i,j=fixed_session()
    own,x,y,z=rules430.FAMILY
    assert j in own
    p.volume[i,x+y,23:26]*=10.
    p.volume[i,z,26:29]*=2.
    p.volume[i,x,26:29]*=.5
    p.volume[i,y,26:29]*=3.
    a=launch(p,0)
    assert a['C']['buy']==29
    p.volume[i,own,23:32]=1e8
    p.volume[i,:,29:32]=1.
    c=launch(p,0)
    # The observed size of the fill relative to actual volume can change retrospectively.
    assert c['C']['over_in'] and not a['C']['over_in']
    assert all(np.array_equal(c['C'][v],a['C'][v]) for v in c['C'].dtype.names if v!='over_in')
    p.close[i,j,28]=np.nan
    p.present[i,j,28]=False
    p.volume[i,:,29:32]=10000.
    c=launch(p,0)
    assert c['C']['status']=='filter' and c['C']['buy']==29
    p.close[i,x+y,27]=np.nan
    p.present[i,x+y,27]=False
    assert launch(p,0)['C']['buy']==32


def test_fallback_and_forecast_do_not_require_afternoon():
    p,i,j=fixed_session()
    before=rules430.prepare(p)
    p.close[i,:,23:]=99.
    p.present[i,j,45:]=False
    p.close[i,j,45:]=np.nan
    p.open[i,j,45:]=np.nan
    a=launch(p,0)
    assert a['T']['sell']==62 and a['T']['early_miss']
    after=rules430.prepare(p)
    for lag in (0,1):
        left,right=before[1][lag][0],after[1][lag][0]
        assert left.x==right.x and left.z==right.z
        assert left.order==right.order and left.order.hour==13 and left.order.minute==40


def test_survey_uses_unchanged_timing_and_finite_results():
    panel=list(make('external'))[::6]
    dates=sorted({r.day for r in panel})
    p=SimpleNamespace(notice={t:{d:d.toordinal() for d in dates} for t in (0,1)})
    rows=[replace(r,x=(*r.x,1.),z=(float(r.day.toordinal()%9==0),)) for r in panel]
    panels=dict(enumerate((rows,rows)))
    a=support.estimate_all(p,panels)
    from series10.notice_model import estimate_all
    b=estimate_all(p,panels)
    assert a[:4]==b[:4] and len(a[1]['t'])>125
    for data in (a,b):
        assert max(r['error'] for r in data[4][0])<1.e-6


def test_unknown_plan_retains_time_controls_and_weekday_whether_event_or_not():
    p,i,j=fixed_session()
    d=p.calendar[i].date()
    p.close[i,j,25]=99.8
    for target in (d,d+timedelta(days=12)):
        previous=p.calendar[i-1].date()
        rules430.obtain(p,lambda t:[] if t<=previous else [(previous,target)])
        a=launch(p,0)
        assert np.array_equal(a['A'],a['K'] if target==d else a['T'])
        assert np.array_equal(a['L'],a['T'])
        assert a['F']['buy']==23 and a['U']['buy']==26
        assert a['P']['buy']==(26 if d.weekday()==4 else 4)
    rules430.obtain(p,lambda t:[])
    a=launch(p,0)
    assert all(np.array_equal(a[k],a['T']) for k in 'ABCLMNHJKGI')
    assert a['F']['buy']==23 and a['U']['buy']==26
    p.present[i,j,22]=False
    p.open[i,j,22]=p.close[i,j,22]=np.nan
    book,rows=rules430.prepare(p)
    assert book[0]['status']=='filter' and book[0]['posted']==0
    assert not rows[0][0].x[-1] and np.isfinite(rows[0][0].x).all()
