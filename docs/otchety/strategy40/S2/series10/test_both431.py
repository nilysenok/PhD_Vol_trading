"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import both_model as support,rules431,verify431,parallel,verify
from series10.test_fx import sample
from series10.both_views import rows,sheet
from series10.both_views import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(431)==(FOLDER/'VIEWS431.csv').read_text()
    a=list(rows(431).values())
    assert len(a)==1232 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from datetime import date,timedelta
from series10 import access


def invented():
    p,_=sample()
    p.close[96:134:2,0,44]=99.8
    p.close[97:135:2,0,3]=99.8
    p.close[96:134:2,1:16,50]=99.7
    plan=[]
    for year in (2018,2019):
        events=[date(year,m,5) for m in ((2,4,6,8,9,10,11,12) if year==2018 else (1,2,3,5,7,9,10,12))]
        for d in events:
            plan.append((date(year-1,8,1),d-timedelta(days=1),d))
    clock,_=access.clock_for(431)
    return p,dict(cbr=clock.events([(date(2018,10,1),date(2018,12,5))]),fomc=clock.events(plan,2))


def test_all_response_books_and_both_deliveries(monkeypatch):
    from series10.both_cycle import gross_check
    p,view=invented()
    rules431.obtain(p,view)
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
        support.run(p,loc,431)
        module=enriched(rules431)
        sc,attr,spec=parallel.collect([parallel.calculate(p,431,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,431)
        result=dict(number=431,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify431.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(431,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1232 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES431.csv' in appendix(431,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify431.reconstruct(check,other)
        verify431.analyze(check,loc)
        result=verify.audit(check,'fake',431,root,loc,tuple(sc))
        assert result['comparisons']==660 and len(result['totals'])==11


def fixed():
    p,clocks=invented()
    p.open[:]=p.close[:]=100.
    i=p.calendar.get_loc('2019-01-05')
    p.close[i,0,44]=p.close[i,1,44]=99.8
    p.open[i,0,45]=99.8
    p.close[i+1,0,3]=99.8
    p.close[i+1,0,44]=99.
    p.close[i+1,1,44]=99.8
    p.close[i,2:17,50]=99.5
    rules431.obtain(p,clocks)
    return p,i


def launch(p,delay):
    rules=rules431.rules(p)
    return {k:x[0] for k,x in mixed(p,rules,Scenario(delay=delay),rules431.GROUPS).items()}


@pytest.mark.parametrize('delay',[0,1])
def test_winner_is_fixed_even_if_opening_is_unavailable(delay):
    p,i=fixed()
    rank=rules431.source(p).signal
    assert rank[i,0] and rank[i+1,1]
    a=launch(p,delay)
    assert a['C']['buy']==4+delay and a['C']['day']==i+1-p.first
    assert a['T']['buy']==45+delay and a['T']['sell']==62+delay
    assert a['A']['sell']==a['B']['sell']==51+delay
    assert a['C']['sell']==8+delay
    p.open[i,0,45+delay]=np.nan
    p.present[i,0,45+delay]=False
    p.close[i,0,45+delay]=np.nan
    b=launch(p,delay)
    assert np.array_equal(rank,rules431.source(p).signal)
    assert b['T']['j']==0 and b['T']['status']=='no_open'
    assert b['T']['posted']==a['T']['posted'] and b['C']['q']>0
    assert b['C']['trigger_day']==b['T']['day']
    assert all(a['C'][k]==b['C'][k] for k in ('trigger_day','buy','sell','guard','day','o','x'))
    # A realized evening loss in a peer wallet can lower the common cap before the next order.
    seen=min([0]+[int(r['net']) for r in a.values() if r['day']==a['T']['day'] and 0<r['sell']<54])
    assert (a['C']['limit']<b['C']['limit'])==(seen<0)
    assert a['C']['posted']<=b['C']['posted']
    assert not b['C']['next_net'] and not b['C']['future_net'].any()


@pytest.mark.parametrize('delay',[0,1])
def test_held_origins_have_no_dependency_on_tomorrow(delay):
    p,i=fixed()
    a=launch(p,delay)
    p.close[i+1,0,3]=100.
    b=launch(p,delay)
    assert b['C']['status']=='filter' and not b['C']['posted'] and b['H']['q']>0
    for key in 'TAB':
        assert np.array_equal(a[key],b[key])
    for h in range(51+delay,53):
        p.present[i,0,h]=False
        p.open[i,0,h]=p.close[i,0,h]=np.nan
    c=launch(p,delay)
    for k in 'AB':
        assert c[k]['early_due']==51+delay and c[k]['early_miss'] and c[k]['sell']==62+delay
        assert c[k]['future_net'].sum()==c[k]['next_net']
    for group in rules431.FAMILY[:3]:
        p.present[i,group[0],49]=False
        p.close[i,group[0],49]=np.nan
    d=launch(p,delay)
    assert not d['B']['early_due'] and d['B']['sell']==62+delay
    assert d['A']['early_due']==51+delay


@pytest.mark.parametrize('gap',[7,8])
def test_seven_day_deadline_not_visible_at_first_decision(gap):
    p,i=fixed()
    p.calendar=p.calendar[:i+1].append(p.calendar[i+1:]+timedelta(days=gap-1))
    p.days=p.calendar[p.first:]
    a=launch(p,0)
    assert bool(a['C']['q'])==bool(a['H']['q'])==(gap==7)
    assert a['T']['q']>0 and a['T']['sell']==62


def test_release_two_dates_year_edge_and_ordinary_zero():
    import pandas as pd
    clock,pins=access.clock_for(431)
    assert set(pins)=={'fomc','cbr'}
    d=date(2018,12,30)
    days=[d+timedelta(days=n) for n in range(5)]
    ends=[days[2],days[4]]+[date(2019,m,12) for m in range(2,8)]
    plan=[(d,r-timedelta(days=1),r) for r in ends]
    us=clock.events(plan,2)
    assert not us(days[0]) and not us(days[1]) and len(us(days[2]))==8
    p=SimpleNamespace(calendar=pd.DatetimeIndex(days))
    views=dict(fomc=us,cbr=clock.events([(days[1],days[3])]))
    rules431.obtain(p,views)
    assert p.band[0].tolist()==['unknown','unknown','end22','weekday','end22']
    assert p.band[1].tolist()==['unknown','unknown','unknown','weekday','end22']
    assert p.cbr[0][2]=='ordinary' and p.cbr[1][2]=='unknown' and p.cbr[1][3]=='meeting_else'
    assert p.cbr[0][4]==p.cbr[1][4]=='unknown' and p.band[0][4]=='end22'
    assert all(verify431.hour(t)==(21 if 4<=t.month<=7 else 22) for t in ends if t.month!=3)
    verify431.reconstruct(p,views)
    assert all(p.labels[i,lag]==p.band[lag][i] and p.domestic[i,lag]==p.cbr[lag][i]
               for lag in (0,1) for i in range(len(days)))


@pytest.mark.parametrize('issue',['valid','changed','wrong','missing'])
def test_joint_clock_has_one_lifetime_and_distinct_signatures(issue):
    import os
    with TemporaryDirectory(dir=TEMP) as path:
        log=Path(path)/'sample.jsonl'
        order=[]
        class Clock:
            def spec(self,key):
                return {key:'fictitious'}
            def load(self,key,gate):
                order.append(key)
                assert gate(self.spec(key)) is True
                if key=='fomc' and issue=='changed':
                    access.append(log,'pair','ERROR')
                if key=='fomc' and issue=='missing':
                    return None
                gate(self.spec('cbr' if key=='fomc' and issue=='wrong' else key))
                return lambda day:(day,key)
        clock=Clock()
        data=access.append(log,'pair','START',pid=os.getpid(),role='audit',code={'a':1},
            calendar=access.CALENDAR,external={k:clock.spec(k) for k in ('cbr','fomc')})
        def bind():
            return access.obtain(clock,log,data,lambda:{'a':1})
        if issue!='valid':
            with pytest.raises(ValueError):
                bind()
        else:
            views=bind()
            day=date(2018,1,1)
            assert all(y(day)==(day,k) for k,y in views.items())
            access.append(log,'pair','COMPLETE')
            for v in views.values():
                with pytest.raises(ValueError):
                    v(day)
        assert order==['cbr','fomc']
