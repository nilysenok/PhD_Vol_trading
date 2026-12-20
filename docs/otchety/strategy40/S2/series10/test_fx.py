"""Observation dates, missingness, exact cutoffs, stress and same-budget orders."""
from datetime import date,timedelta
from decimal import Decimal
import numpy as np
import pytest
from series04.test_holds import Scenario,example
from series04.longbook import order,block
from series07.at_open import mixed
from series10.fx import updates,slopes,category
from series10.rules418 import decision,GROUPS


def test_new_source_and_lag_no_fill_across_stale_or_before_start():
    from series10.access import clock_for
    clock,_=clock_for(418)
    start=date(2015,1,1)
    day=lambda n:start+timedelta(days=n)
    view=clock.levels([(day(k),Decimal(v)) for k,v in [(0,2),(1,2),(10,4),(12,3),(20,6),(21,4)]])
    dates=[day(k) for k in (-2,0,1,2,5,11,13,19,21,22)]
    a,b,c=updates(dates,view,0)
    assert np.array_equal(np.flatnonzero(a),[3,6,9]) and b[3]==1 and c[3]==0
    assert c[6]<0 and np.isnan(c[4]) and np.isnan(c[5])
    a,b,c=updates(dates,view,1)
    assert np.array_equal(np.flatnonzero(a),[4,7]) and b[4]==4 and b[7]==7
    a,b,c=updates([day(0),day(2),day(9)],view,1)
    assert not a.any()


def test_only_last_sixty_updates_of_previous_120():
    t=np.arange(128,dtype=float)
    f=np.where(t%2==0,t,np.nan)
    r=np.column_stack((2*t+3,-2*t))
    x=slopes(r,f)
    assert np.isnan(x[118]).all() and np.allclose(x[119],[2.,-2.])
    assert np.allclose(x[120],[2.,-2.])
    r[120:]=10000.
    assert np.allclose(slopes(r,f)[120],x[120])
    r[0]=np.nan
    assert np.isnan(slopes(r,f)[120]).all()
    assert np.isnan(slopes(r,np.ones_like(t)*.12)).all()


@pytest.mark.parametrize('f,beta,band,early',[
    (0.,1.,'partial',False),(.01,0.,'partial',False),(.01,1.,'support',False),
    (-.02,1.,'full',True),(-.01999999996,1.,'full',True),(-.01999999994,1.,'partial',True),
    (-.00000000004,1.,'partial',False),(-.00000000006,1.,'partial',True),
    (np.nan,1.,'no_update',False),(.02,np.nan,'no_beta',False)])
def test_boundaries(f,beta,band,early):
    assert category(-.02,f,beta)==(band,early)


def fake():
    p,x=example()
    x[121:126,0]=True
    x=block(p,x,4)
    assert np.array_equal(np.flatnonzero(x[:,0]),[120,125])
    src=order(p,np.full(x.shape,-.02),np.ones(x.shape),x,224)
    p.fx={h:(np.ones(139,int),np.ones(139,int),np.full(139,f),np.ones(x.shape))
          for h,f in enumerate((-.02,.01))}
    return p,src,np.full(x.shape,43)


@pytest.mark.parametrize('lag',[0,1])
def test_shared_cash_and_guards_never_see_execution_bar(lag):
    p,src,e=fake()
    p.present[121,0,8]=False
    p.open[121,0,9]=80.
    p.open[120,0,43+lag]=100.5
    def trial():
        return mixed(p,decision(p,src,e),Scenario(delay=lag),GROUPS)
    b=trial()
    assert b['A'][0]['status']==b['B'][0]['status']=='filter' and not b['A'][0]['posted']
    for key in 'CTUVLMN':
        a=b[key][0]
        assert a['q']==a['posted'] and a['buy']==43+lag
        assert a['sell']==(63 if key in 'CV' else 224)
        assert b[key][1]['posted']<a['posted']
    for value,reason in ((100.51,'guard'),(np.nan,'no_open')):
        p.open[120,0,43+lag]=value
        p.present[120,0,43+lag]=np.isfinite(value)
        t=trial()
        assert t['T'][0]['posted']==b['T'][0]['posted']
        assert t['T'][0]['status']==reason and not t['T'][0]['future_net'].any()
    p.fx[0][2][120]=0.
    a=decision(p,src,e)
    assert a['B'].accept[120,0] and not a['A'].accept[120,0]
    assert not p.negative[0][120,0]


def sample():
    import pandas as pd
    from series10.access import clock_for
    p,_=example()
    p.first=95
    p.calendar=pd.date_range('2018-09-07',periods=len(p.open))
    p.days=p.calendar[p.first:]
    p.rf=np.full(len(p.days),.0001)
    p.split=(p.days.year<2019).sum()
    assert 0<p.split<len(p.days)
    rng=np.random.default_rng(42)
    p.close[:]=100+rng.normal(0,.08,p.open.shape)
    p.close[:,:,45]=100+rng.normal(0,.4,p.open.shape[:2])
    for n in range(96,134,3):
        p.close[n-1,:7,45]=100.+n/30.
        p.close[n,:7,9]=96.
        p.open[n,:7,10]=96.
        p.close[n,:7,11]=98.
    rows=[(d,Decimal(str(v))) for d,v in zip(p.calendar.date,rng.uniform(58,62,len(p.calendar)))]
    clock,_=clock_for(418)
    view=clock.levels(rows)
    p.rights={}
    p.screen_ok=False
    return p,view


def test_rebuild_on_artificial_history():
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from k12dev import TEMP
    from series10 import screen,verify418,rules418
    from series10.parallel import calculate
    p,view=sample()
    rules418.obtain(p,view)
    with TemporaryDirectory(dir=TEMP) as folder:
        folder=Path(folder)
        screen.run(p,folder)
        sc,_,_,_=calculate(p,418,folder,('late',))
        check,other=sample()
        verify418.reconstruct(check,other)
        verify418.analyze(check,folder)
        assert len(check.screen_book)>=20
        rule=rules418.rules(p)
        arrays={}
        for k,r in rule.items():
            arrays[k+'entry']=p.entries[k][p.first:]
            for f in ('reference','scale','shock','signal','accept','weight','anchor','target'):
                arrays[k+f]=np.broadcast_to(getattr(r,f),r.signal.shape)[p.first:]
        verify418.verify418(check,arrays)
        with np.load(folder/'late.npz') as data:
            check.prove_pairs(dict(data),sc['late']['extra'],Scenario(delay=1))


def test_full_book_and_rational_replay(monkeypatch):
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from types import SimpleNamespace
    from k12dev import TEMP,sha,write
    from series10 import parallel,verify,rules418,screen,verify418
    from series04.runner import decide
    from series05.runner import enriched
    from performance import judge
    from series10.runner import gross_check
    p,view=sample()
    rules418.obtain(p,view)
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
        screen.run(p,loc)
        module=enriched(rules418)
        sc,attr,spec=parallel.collect([parallel.calculate(p,418,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,418)
        result=dict(number=418,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify418.delay_proof(root)
        import json,csv
        from series10.outcomes import outcomes,appendix
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(418,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==626 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES418.csv' in appendix(418,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=sample()
        verify418.reconstruct(check,other)
        verify418.analyze(check,loc)
        result=verify.audit(check,'fake',418,root,loc,tuple(sc))
        assert result['comparisons']==396 and len(result['totals'])==11


def test_boundary_order_and_exchange_lag_are_distinct():
    from datetime import datetime,time
    from k12dev import GRID
    from series10 import screen,rules418
    from series10.runner import delay_change
    p,view=sample()
    rules418.obtain(p,view)
    book,panels=screen.prepare(p)
    for lag in (0,1):
        for r,v in zip(book,panels[lag]):
            clock=datetime.combine(v.day,time.min,tzinfo=screen.CLOCK)+timedelta(minutes=int(GRID[r['buy']]))
            assert v.x_at==clock==v.quote_at and v.order==clock+timedelta(microseconds=1)
            if r['q']:
                assert v.fill==clock+timedelta(microseconds=2)
    a=book.copy()
    b=a.copy()
    b['buy']+=1
    assert delay_change(a,b)['delta']==0
    b[0]['o']*=1.001
    v=delay_change(a,b)
    assert v['changed']==1 and v['price']<0 and v['size']==-v['price']
    b[1]['buy']-=1
    with pytest.raises(AssertionError):
        delay_change(a,b)
