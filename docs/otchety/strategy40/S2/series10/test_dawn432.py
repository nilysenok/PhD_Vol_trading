"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import dawn_model as support,rules432,verify432,parallel,verify
from series10.test_fx import sample
from series10.dawn_views import rows,sheet
from series10.dawn_views import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(432)==(FOLDER/'VIEWS432.csv').read_text()
    a=list(rows(432).values())
    assert len(a)==1705 and sum(v[0]=='screen' for v in a)==176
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
    p.market[:,1,0]=99.
    p.market[:,1,3]=99.1
    p.market[:,2,3]=100.
    p.close[56:134,:,2]=99.8
    p.close[97:135:2,0,3]=99.8
    p.close[96:134:2,1:16,50]=99.7
    plan=[]
    for year in (2018,2019):
        events=[date(year,m,5) for m in ((2,4,6,8,9,10,11,12) if year==2018 else (1,2,3,5,7,9,10,12))]
        for d in events:
            plan.append((date(year-1,8,1),d-timedelta(days=1),d))
    clock,_=access.clock_for(432)
    return p,dict(fomc=clock.events(plan,2))


def test_all_response_books_and_dawn_deliveries(monkeypatch):
    from series10.dawn_cycle import gross_check
    p,view=invented()
    rules432.obtain(p,view)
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
        support.run(p,loc,432)
        module=enriched(rules432)
        sc,attr,spec=parallel.collect([parallel.calculate(p,432,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,432)
        result=dict(number=432,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify432.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        assert pre['comparisons']['t']['pre'] or pre['comparisons']['t']['post']
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(432,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1705 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES432.csv' in appendix(432,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify432.reconstruct(check,other)
        verify432.analyze(check,loc)
        result=verify.audit(check,'fake',432,root,loc,tuple(sc))
        assert result['comparisons']==880 and len(result['totals'])==11


def fixed():
    p,clocks=invented()
    p.open[:]=p.close[:]=100.
    p.market[:]=100.
    i=p.calendar.get_loc('2019-01-05')
    p.close[i,0,44]=p.close[i,1,44]=99.8
    p.open[i,0,45]=99.8
    p.close[i+1,0,1:6]=99.8
    p.market[i+1,1:5,:]=99.9
    rules432.obtain(p,clocks)
    return p,i


def launch(p,delay):
    rules=rules432.rules(p)
    return {k:x[0] for k,x in mixed(p,rules,Scenario(delay=delay),rules432.GROUPS).items()}


@pytest.mark.parametrize('delay',[0,1])
def test_order_before_opens_and_on_last_recovery(delay):
    p,i=fixed()
    rank=rules432.source(p).signal
    a=launch(p,delay)
    assert a['C']['buy']==6+delay and a['C']['day']==i+1-p.first
    assert a['C']['sell']==8+delay
    assert a['T']['buy']==45+delay and a['T']['sell']==62+delay
    assert a['B']['status']=='filter' and a['A']['q'] and a['A']['buy']==2+delay
    assert np.array_equal(a['K'],a['C']) and np.array_equal(a['C'],a['E'])
    assert all(not a['C'][k].any() for k in ('marks','future_net','next_net'))
    p.open[i,0,45+delay]=np.nan
    p.present[i,0,45+delay]=False
    p.close[i,0,45+delay]=np.nan
    b=launch(p,delay)
    assert np.array_equal(rank,rules432.source(p).signal)
    assert b['T']['j']==0 and b['T']['status']=='no_open'
    assert b['T']['posted']==a['T']['posted'] and b['C']['q']>0
    assert b['C']['trigger_day']==b['T']['day']
    assert np.array_equal(a['C'],b['C'])
    k=6+delay
    p.open[i+1,0,k]=p.close[i+1,0,k]=np.nan
    p.present[i+1,0,k]=False
    c=launch(p,delay)
    assert c['C']['status']=='no_open' and c['C']['posted']==b['C']['posted']
    for h in ('H','A','T'):
        changed=[f for f in c[h].dtype.names if not np.array_equal(c[h][f],b[h][f])]
        assert changed==(['bars'] if h!='T' else [])
        assert b[h]['bars']-c[h]['bars']==int(h!='T')


@pytest.mark.parametrize('gap',[7,8])
def test_calendar_gap_and_late_clock(gap):
    p,i=fixed()
    p.calendar=p.calendar[:i+1].append(p.calendar[i+1:]+timedelta(days=gap-1))
    p.days=p.calendar[p.first:]
    a=launch(p,0)
    assert bool(a['C']['q'])==bool(a['H']['q'])==(gap==7)
    assert a['T']['q']>0 and a['T']['sell']==62


def test_index_gap_is_not_replaceable():
    p,i=fixed()
    p.market[i+1,1,0]=100.
    a=launch(p,0)
    assert a['B']['q']>0 and not a['C']['q']
    p.market[i+1,1,:]=np.nan
    b=launch(p,0)
    assert not b['B']['q'] and not b['C']['q'] and not b['K']['q']
    assert b['A']['q'] and b['H']['q']
    p.market[i+1,1,:]=99.
    p.market[i+1,2,:]=np.nan
    c=launch(p,0)
    assert not c['C']['posted'] and not c['K']['posted'] and c['C']['buy']==3


def test_no_cherry_picking_after_first_index_return():
    p,i=fixed()
    p.market[i+1,2,3]=100.
    p.close[i+1,0,2]=100.
    a=launch(p,0)
    assert a['K']['q'] and a['K']['buy']==3 and a['C']['status']=='filter' and a['C']['buy']==3
    p.close[i+1,0,2]=100.*np.exp(-.0014)
    b=launch(p,0)
    assert b['C']['q'] and b['C']['buy']==3
    p.market[i+1,3:,:]=np.nan
    p.close[i+1,0,3:]=105.
    c=launch(p,0)
    assert np.array_equal(c['C'],b['C'])


def test_late_plan_uses_evening_date_at_year_boundary():
    p,_=invented()
    clock,pins=access.clock_for(432)
    assert list(pins)==['fomc']
    i=p.calendar.get_loc('2018-12-31')
    dates=[date(2018,12,31)]+[date(2019,m,12) for m in range(1,8)]
    # Only a complete plan can be known. Use an earlier publication for all but the synthetic clock.
    ends=[date(2018,m,12) for m in range(3,10)]+[dates[0]]
    view=clock.events([(date(2017,9,1),v-timedelta(days=1),v) for v in ends],2)
    rules432.obtain(p,dict(fomc=view))
    assert all(p.band[q][i]=='end22' and p.band[q][i+1]=='unknown' for q in (0,1))
    assert all(p.notice[q][p.calendar[i+1].date()]==date(2017,9,1).toordinal() for q in (0,1))
    d=date(2019,1,5)
    ends=[d]+[date(2019,m,12) for m in range(2,9)]
    view=clock.events([(d-timedelta(days=2),v-timedelta(days=1),v) for v in ends],2)
    rules432.obtain(p,dict(fomc=view))
    i=p.calendar.get_loc(str(d))
    assert p.band[1][i]=='unknown' and p.band[0][i]=='end22' and p.band[1][i+1]=='other'
    assert p.calendar[i+1].date() not in p.notice[1]
    verify432.reconstruct(p,dict(fomc=view))
    assert all(p.labels[i,lag]==p.band[lag][i] for lag in (0,1))


def test_morning_information_set_and_missing_previous_mark():
    from series10.dawn_order import snapshot
    p,d=fixed()
    t=d+1
    r,rows=rules432.prepare(p)
    assert rows[0][0].x[-1] and rows[0][0].z==(1.,)
    p.market[t,2:,:]=np.nan
    p.open[t,0,2:]=101.
    p.close[t,0,2:]=88.
    s,other=rules432.prepare(p)
    assert all(rows[h][0].x==other[h][0].x for h in (0,1))
    assert r[0]['q'] and not s[0]['q'] and r[0]['posted']==s[0]['posted']
    p.market[d,44:,3]=np.nan
    assert np.isnan(snapshot(p,d,0)[0][:2]).all()
    g=launch(p,0)
    assert g['A']['posted'] and all(not g[k]['posted'] for k in 'BCK')


def test_share_and_distinct_matched_dates_are_separate():
    from series10.dawn_order import matched
    p=SimpleNamespace(split=5,first=0,band={0:np.array(['weekday','end21','weekday','end22','end21','end22'])})
    values=[(.01,.03),(.01,.03),(.01,.03),(.01,.03),(-.01,.03),(np.nan,.03)]
    p.dawn={(k,0):(a,0,0) for k,a in enumerate(values)}
    book=np.zeros(6,dtype=[('trigger_day','i4'),('net','i8'),('j','i2')])
    book['trigger_day']=np.arange(6)
    w=book.copy()
    w['net']=[203,100,150,232,0,0]
    m=matched(p,book,w,book,w)
    assert m['neighbors']==[[[1,0],[3,0]],[]]
    assert m['missing_gap']==[0,1] and m['no_match']==[1,0]
    assert m['match_t']==[-.74,0.] and m['match_wait']==[0.,0.]
    assert m['match_distinct']==[1,0]


@pytest.mark.parametrize('cause',[1,2,3,4,5,6,7,8])
def test_reason_at_actual_observation(cause):
    from series10.dawn_check import why
    p,d=fixed()
    t=d+1
    if cause==2:
        p.market[t,1,:]=np.nan
    if cause==3:
        p.market[t,1,0]=100.
    if cause==4:
        p.market[t,5,3]=np.nan
    if cause==5:
        p.close[t,0,5]=np.nan
    if cause==6:
        p.market[t,5,3]=99.
    if cause==7:
        p.close[t,0,5]=100.
    if cause==8:
        p.calendar=p.calendar[:t].append(p.calendar[t:]+timedelta(days=7))
        p.days=p.calendar[p.first:]
    r=rules432.rules(p)
    for k in 'CK':
        expected=1 if k=='K' and cause==7 else cause
        assert p.episode[k][t,0]==why(p,d,0,k)==expected
        assert r[k].accept[t,0]==(expected==1)
        assert p.entries[k][t,0]==(2 if cause in (2,3,8) else 6)
