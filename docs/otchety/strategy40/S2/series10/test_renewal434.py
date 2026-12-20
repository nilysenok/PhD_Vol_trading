"""Announced dates and ordinary days."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import renewal_model as support,rules434,verify434,parallel,verify
from series10.test_fx import sample
from series10.renewal_views import rows,sheet
from series10.renewal_views import outcomes,appendix
from series10.access import FOLDER
from k12dev import TEMP,sha,write
from series04.test_holds import Scenario
from series04.runner import decide
from series05.runner import enriched
from series07.at_open import mixed
from performance import judge


def test_registration():
    assert sheet(434)==(FOLDER/'VIEWS434.csv').read_text()
    a=list(rows(434).values())
    assert len(a)==1700 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from datetime import date,timedelta
from series10 import access


def invented():
    p,_=sample()
    p.close[:,:,1]=94.
    p.close[97:120:2,0,1]=102.
    clock,pins=access.clock_for(434)
    assert list(pins)==['index']
    return p,clock.events([(date(2018,11,30),date(2018,12,24),('А ао',),()),
                           (date(2019,1,1),date(2019,1,19),('Группа ЛСР ао','Иное'),('Мечел ап','Я аб'))])


def test_all_response_books_and_renewal_deliveries(monkeypatch):
    from series10.renewal_cycle import gross_check
    p,view=invented()
    rules434.obtain(p,view)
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
        support.run(p,loc,434)
        module=enriched(rules434)
        sc,attr,spec=parallel.collect([parallel.calculate(p,434,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,434)
        result=dict(number=434,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify434.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        assert pre['renewals']>0
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(434,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1700 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES434.csv' in appendix(434,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify434.reconstruct(check,other)
        verify434.analyze(check,loc)
        result=verify.audit(check,'fake',434,root,loc,tuple(sc))
        assert result['comparisons']==792 and len(result['totals'])==11



from series10 import renewal as m,renewal_check as second


def make(left=2,pub=-1,up=('A',),down=()):
    p,_=invented()
    i,j=p.calendar.get_loc('2018-12-29'),0
    d=p.calendar[i].date()
    clock,_=access.clock_for(434)
    view=clock.events([(d+timedelta(days=pub),d+timedelta(days=4+left),up,down)])
    m.obtain(p,view)
    second.reconstruct(p,view)
    p.close[:]=p.open[:]=p.market[:]=100.
    p.n=np.zeros(p.close.shape[:2],bool)
    p.evening=p.n
    p.goal=np.full(p.n.shape,100.)
    p.raw=(None,None,(p.goal,))
    return p,i,j


def term(p,i,j,k):
    a=m.schedule(p,k,i,j)
    assert a==second.length(p,k,i,j)
    return a


@pytest.mark.parametrize('left',[-1,0,1,5,6,7,9])
def test_date_known_at_renewal(left):
    p,i,j=make(left)
    assert term(p,i,j,'A')==(4 if 0<left<=6 else 8)
    assert term(p,i,j,'V')==term(p,i,j,'A')
    assert term(p,i,j,'B')==8
    assert term(p,i,j,'C')==(min(4+left,8) if 0<left<=6 else 8)
    assert m.phase(p,i,0)==('unknown' if left<0 else 'effective' if not left else 'far' if left>6 else 'known')
    p.n[i+3,j]=True
    assert all(term(p,i,j,k)==4 for k in m.BOOKS)
    p.n[i+3,j]=False
    p.n[i+4,j]=True
    assert term(p,i,j,'T')==8


def test_new_information_on_purchase_and_renewal_days():
    for pub in (0,1,2,3,4):
        p,i,j=make(3,pub)
        assert term(p,i,j,'V')==8
        assert term(p,i,j,'A')==(4 if pub<4 else 8)
        assert term(p,i,j,'L')==(4 if pub<3 else 8)
        assert m.phase(p,i,0)==('fresh' if pub<4 else 'unknown')
        assert m.phase(p,i,1)==('fresh' if pub<3 else 'unknown')
    for cleaned in ((),('МЕЧЕЛ ап','Л.С.Р')):
        p,i,j=make(2,-1,cleaned)
        assert term(p,i,j,'H')==4 and term(p,i,j,'K')==6
        assert term(p,i,j,'A')==term(p,i,j,'C')==8
        assert m.phase(p,i,0)==('cleaned' if cleaned else 'empty')


def test_third_friday_is_an_ordinary_calendar_rule():
    for i in range(365):
        d=date(2018,1,1)+timedelta(days=i)
        assert (1<=m.periodic(d)<=6)==bool(second.seasonal(d))
    assert m.periodic(date(2018,12,15))==6 and m.periodic(date(2018,12,20))==1
    assert m.periodic(date(2018,12,21))==0


def test_price_volume_decision_and_timing():
    p,i,j=make()
    t=i+4
    p.close[t,j,1]=100.*np.exp(-.0014)
    p.volume[t,j,:2]=200000.
    assert not m.market_order(p,t,j)[-1]
    p.volume[t,j,:2]=201000.
    assert term(p,i,j,'B')==4
    p.close[t+1:,j,:]=150.
    assert term(p,i,j,'B')==4
    p.present[t,j,1]=False
    assert term(p,i,j,'B')==8
    p.close[t+1:t+3,j,:2]=99.
    p.volume[t+2,j,:2]=300000.
    assert term(p,i,j,'B')==8
    p.volume[t+1,j,:2]=300000.
    assert term(p,i,j,'B')==5
    p.present[t-20:t,j,0]=False
    assert term(p,i,j,'B')==8


def test_after_boundary_requires_new_observation():
    p,i,j=make()
    assert term(p,i,j,'C')==6
    p.close[i+6,j,1]=np.nan
    assert term(p,i,j,'C')==7
    p.close[i+7,j,1]=99.
    assert term(p,i,j,'C')==8
    p.close[i+8,j,1]=np.nan
    assert term(p,i,j,'C')==8
    p.calendar=p.calendar[:i+5].append(p.calendar[i+5:]+timedelta(days=5))
    p.close[i+5,j,1]=100.
    assert term(p,i,j,'C')==5
    assert term(p,i,j,'A')==4


@pytest.mark.parametrize('early,late',[(0,0),(1,0),(0,1),(1,1)])
def test_membership_before_either_sale_and_delays(early,late):
    p,view=invented()
    m.obtain(p,view)
    b,rows=m.prepare(p)
    r=next(r for r in b if r['short_sell'])
    i,j=p.first+int(r['day']),r['j']
    for h,flag in ((4,early),(8,late)):
        if flag:
            p.present[i+h,j,8]=False
            p.close[i+h,j,8]=p.open[i+h,j,8]=np.nan
        p.open[i+h,j,8+flag]=87.+h
    book,other=m.prepare(p)
    a=next(v for v in book if v['day']==r['day'] and v['j']==j)
    assert a['short_sell']==8+early and a['sell']==440+late
    assert r['q']==a['q'] and r['screen_value']!=a['screen_value']
    for feed in (0,1):
        assert rows[feed][0].x==other[feed][0].x and rows[feed][0].z==other[feed][0].z
        assert other[feed][0].quote==other[feed][0].fee==0.
        assert other[feed][0].order<other[feed][0].fill<other[feed][0].exit


def test_omitted_at_order_and_same_day_reuse():
    from series10.omitted434 import summarize
    p=SimpleNamespace(split=10,days=list(range(50)))
    b=np.array([(1,0,0,-1,0),(1,1,1,224,4),(1,2,1,440,-5)],
        dtype=[(k,'i4') for k in ('day','j','q','sell','net')])
    x=b.copy()
    x['day']=[6,6,9]
    x['q']=1
    x['net']=[7,8,9]
    more=x[:1].copy()
    more['day']=43
    short=np.concatenate([b,x,more])
    data=summarize(p,b,short)
    assert data['refusal']['net'][0]==.07 and data['sold']['net'][0]==.08
    assert data['busy']['net'][0]==.09 and data['edge']['net'][1]==.07
    from series10 import verify434
    long=np.zeros(3,dtype=b.dtype.descr+[('release','i4')])
    for key in b.dtype.names:
        long[key]=b[key]
    long['release']=9
    verify434.lost(p,long,short,data)


def test_group_purge_with_multiple_eligible_positions():
    from dataclasses import replace
    from series10.test_rebalance433 import invented as sample433
    from series10.rules433 import obtain,prepare
    import series10.rebalance_model as model
    p,view=sample433()
    obtain(p,view)
    _,rows=prepare(p)
    for lag,row in rows.items():
        row.extend([replace(r,symbol='A' + r.symbol,known=r.known+timedelta(days=3))
                    for r in row[::4]])
    _,before,folds,_,_=model.estimate_all(p,rows)
    assert any(g['samples']==2 and g['used'] and g['purged']>0 for g in folds)
    second.validate_groups(p,json.loads(json.dumps(folds)),rows[0])
    amended={lag:[replace(r,gross=r.gross-100) if r.day>date(2019,1,1) and r.fill else r for r in group]
             for lag,group in rows.items()}
    assert model.estimate_all(p,amended)[1]==before


def test_last_slot_and_missing_session_stop():
    p,view=invented()
    m.obtain(p,view)
    b,rows=m.prepare(p)
    r=next(r for r in b if r['short_sell'])
    i,j=p.first+int(r['day']),r['j']
    p.present[i+8,j,8:52]=False
    p.open[i+8,j,8:52]=p.close[i+8,j,8:52]=np.nan
    altered,check=m.prepare(p)
    later=next(v for v in altered if v['day']==r['day'] and v['j']==j)
    assert later['sell']==8*54+52 and rows[0][0].x==check[0][0].x
    p.present[i+8,j,52]=False
    with pytest.raises(ValueError,match='missing sale'):
        m.prepare(p)
