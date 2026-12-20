"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import notice_model as support,rules429,verify429,parallel,verify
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
    assert sheet(429)==(FOLDER/'VIEWS429.csv').read_text()
    a=list(rows(429).values())
    assert len(a)==1056 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from datetime import date,timedelta
from series10 import notice_model


def invented():
    p,_=sample()
    slots=[(d,d+timedelta(days=5)) for d in p.calendar.date[::5]]
    return p,lambda d:tuple(pair for pair in slots if pair[0]<d)

from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.notice_cycle import gross_check
    p,view=invented()
    rules429.obtain(p,view)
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
        support.run(p,loc,429)
        module=enriched(rules429)
        sc,attr,spec=parallel.collect([parallel.calculate(p,429,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,429)
        result=dict(number=429,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify429.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(429,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1056 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES429.csv' in appendix(429,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify429.reconstruct(check,other)
        verify429.analyze(check,loc)
        result=verify.audit(check,'fake',429,root,loc,tuple(sc))
        assert result['comparisons']==572 and len(result['totals'])==11


def test_plans_known_only_after_announcement_and_until_target():
    t=date(2017,1,6)
    days=[t+timedelta(days=k) for k in (-8,-7,0,3,7,10)]
    events=[(days[0],t),(t,days[4])]
    view=lambda day:[r for r in events if r[0]<day]
    today,known=rules429.calendar(days,view,0)
    late,slow=rules429.calendar(days,view,1)
    assert list(today)==['unknown','friday','meeting_fri','ordinary','meeting_fri','unknown']
    assert list(late)==['unknown','unknown','meeting_fri','unknown','meeting_fri','unknown']
    assert known[t]==slow[t]==days[0].toordinal()
    assert known[days[3]]==t.toordinal()
    assert rules429.calendar([days[3]],lambda at:[(t,days[3])],0)[0][0]=='meeting_else'
    with pytest.raises(AssertionError):
        rules429.calendar([days[3]],lambda at:[(t,days[3]),(t,days[4])],0)


def one_day():
    p,_=invented()
    src,start=rules429.source(p)
    i,j=np.column_stack(np.where(src.signal))[0]
    day=p.calendar[i].date()
    yesterday=day-timedelta(days=5)
    rules429.obtain(p,lambda at:[] if at<=yesterday else [(yesterday,day)])
    p.open[i,j]=100.
    p.close[i,j]=100.
    src.reference[i,j]=100.
    return p,src,start,i,j


def launch(p,src,h,delay):
    rules=rules429.choices(p,src,h,rules429.BOOKS)
    return {k:x[0] for k,x in mixed(p,rules,Scenario(delay=delay),rules429.GROUPS).items()}


@pytest.mark.parametrize('delay',[0,1])
def test_announcement_buy_and_sale_do_not_peek(delay):
    p,src,h,i,j=one_day()
    a=launch(p,src,h,delay)
    assert all(x['q']>0 for x in a.values())
    assert a['C']['buy']==23+delay and a['T']['buy']==h[i,j]+delay
    assert a['A']['sell']==a['B']['sell']==21+delay
    assert a['C']['sell']==a['T']['sell']==45+delay
    p.close[i,j,20]=99.
    p.open[i,j,23+delay]=100.51
    b=launch(p,src,h,delay)
    assert b['A']['sell']==21+delay and b['B']['sell']==45+delay
    assert b['C']['status']=='guard' and b['C']['posted']==a['C']['posted']
    for k in 'ABT':
        assert all(b[k][v]==a[k][v] for v in ('posted','guard','buy','o','q'))
    p.close[i,j,22]=np.nan
    assert launch(p,src,h,delay)['C']['status']=='filter'


def test_miss_current_day_and_fallback_next_session():
    p,r,h,i,j=one_day()
    p.present[i,j,21:52]=False
    p.open[i,j,21:52]=np.nan
    a=launch(p,r,h,0)
    for k in 'ABT':
        assert a[k]['sell']==52 and a[k]['next_net']==0 and not a[k]['future_bars'].any()
    p.present[i,j,52]=False
    p.open[i,j,52]=np.nan
    b=launch(p,r,h,0)
    for k in 'ABT':
        assert b[k]['early_miss'] and b[k]['sell']==62 and b[k]['future_bars'][0]>0
        assert b[k]['next_net']==b[k]['future_net'][0]


def test_weights_training_does_not_depend_on_response_or_on_unfinished_labels():
    from series10.fictitious import make
    a=list(make('external'))
    days=sorted({r.day for r in a})
    subset=[r for r in a if r.symbol in ('J1','J2','J3')]
    calendar={d:days[i-i%5].toordinal() for i,d in enumerate(days)}
    p=SimpleNamespace(notice={0:calendar,1:calendar})
    panel=[replace(r,x=(*r.x,1.),z=(float(r.day.toordinal()%5==0),)) for r in subset]
    first,forecasts,folds,ok,checks=notice_model.estimate_all(p,{0:panel,1:panel})
    assert checks[0]==checks[1] and len(checks[0])>100
    assert max(r['error'] for r in checks[0])<1e-8
    fold=next(f for f in folds if f['used'])
    assert fold['dates']==40 and fold['rows']==120
    target=date.fromisoformat(fold['day'])
    eligible=[r for r in panel if r.day<target and r.known.date()<target]
    assert len(eligible)==121
    unfinished={r.day for r in panel if r.known.date()>=target}
    old=[r for r in eligible if r.day not in unfinished]
    now=[r for r in panel if r.day==target]
    assert len(old)==120
    x,_=notice_model.diagnostics(old,now,calendar)
    y,_=notice_model.diagnostics([replace(r,gross=1e7) for r in old],now,calendar)
    assert x==y
    assert all(v['IX'][0]<=v['IX'][1] for v in x)
