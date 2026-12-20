"""Sequential partial liquidation and after-sale information."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import support,rules426,verify426,parallel,verify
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
    assert sheet(426)==(FOLDER/'VIEWS426.csv').read_text()
    a=list(rows(426).values())
    assert len(a)==1056 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from series10.test_metals import invented
from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.split_cycle import gross_check
    p,view=invented()
    rules426.obtain(p,view)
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
        support.run(p,loc,426)
        module=enriched(rules426)
        sc,attr,spec=parallel.collect([parallel.calculate(p,426,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,426)
        result=dict(number=426,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify426.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(426,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==1056 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES426.csv' in appendix(426,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify426.reconstruct(check,other)
        verify426.analyze(check,loc)
        result=verify.audit(check,'fake',426,root,loc,tuple(sc))
        assert result['comparisons']==616 and len(result['totals'])==11




@pytest.mark.parametrize('lag',[0,1])
def test_trigger_quantity_control_and_partial_cancellation(lag):
    p,view=invented()
    rules426.obtain(p,view)
    orders=rules426.rules(p)
    i,j=map(int,np.column_stack(np.where(orders['X'].signal))[0])
    slot=p.entries['X'][i,j]+lag
    p.open[i,j,slot]=96.
    p.goal[i,j]=100.
    p.close[i+1,j,45]=98.
    p.close[i+2,j,1]=97.
    ids,_,_,f,_,codes,fit=p.metal[0]
    f[i+1:i+3]=0.
    codes[i+1]=.02
    codes[i+2]=-.02
    fit[i+1:i+3,j]=[0.,0.,0.,1.]
    def trial():
        b=mixed(p,orders,Scenario(delay=lag),rules426.GROUPS)
        return {key:v[(v['day']==i-p.first)&(v['j']==j)][0] for key,v in b.items()}
    a=trial()
    assert a['C']['trim_q']>0 and a['U']['sell']==100+lag
    assert a['C']['trim_sell']==a['U']['sell'] and a['X']['sell']==a['A']['sell']==a['C']['sell']==224
    assert a['T']['sell']==a['B']['sell']==116
    assert a['T']['fee']==sum(a['T'][k] for k in ('fee_buy','trim_fee','fee_final'))
    ids[i+2]=0
    b=trial()
    assert b['C']['sell']==116 and b['A']['sell']==224
    for field in ('q','buy','debit','trim_q','trim_sell','trim_fee','trim_credit'):
        assert a['C'][field]==b['C'][field]
    p.present[i+1,j,46+lag:53]=False
    p.open[i+1,j,46+lag:53]=np.nan
    c=trial()
    assert all(v['sell']==224 and not v['trim_q'] and not v['next_fact'] for v in c.values())
    assert c['B']['trim_miss']
    p.close[i+1,j,45]=97.
    p.close[i+2,j,45]=98.
    assert trial()['T']['trim_sell']==154+lag


def test_single_lot_and_odd_lot():
    from series10.halfway import fill
    from book import FIELDS,price,charge
    from series04.longbook import EXTRA
    p,view=invented()
    rules426.obtain(p,view)
    orders=rules426.rules(p)
    i,j=map(int,np.column_stack(np.where(orders['X'].signal))[0])
    p.goal[i,j]=100.
    p.close[i+1,j,45]=98.
    for q,n in [(10,0),(20,10),(30,10)]:
        row=np.zeros(1,dtype=FIELDS+EXTRA+p.extra_fields)[0]
        fill(p,'T',row,Scenario(),i,j,10,96.,q,10,*charge(q,price(96.,2)))
        assert row['trim_q']==n
        assert bool(row['trim_due'])==bool(n)
        assert row['fee']==row['fee_buy']+row['trim_fee']+row['fee_final']


def test_midnight_and_future_label():
    from datetime import datetime,time,timedelta
    from series10.screen import CLOCK
    raw=list(make('external'))[::4]
    data=[replace(r,x=(*r.x,1.)) for r in raw]
    a=data[0].day
    boundary=a+timedelta(days=68)
    stop=datetime.combine(boundary,time.min,tzinfo=CLOCK)
    for i,r in enumerate(data):
        if r.day==a:
            data[i]=replace(r,known=stop)
    panels={0:data,1:data}
    _,pred,folds,_=support.estimate(panels)
    same=next(f for f in folds if f['day']==boundary.isoformat())
    assert same['dates']==63
    early=next(f for f in folds if f['day']==(boundary+timedelta(days=1)).isoformat())
    assert early['dates']==65
    shifted=[replace(r,gross=r.gross*100) if r.day>=boundary else r for r in data]
    _,second,_,_=support.estimate({0:shifted,1:shifted})
    for name in pred:
        assert [r[:2] for r in pred[name]]==[r[:2] for r in second[name]]
        assert all(r==s for r,s in zip(pred[name],second[name]) if r[0]<=boundary.isoformat())


def test_forecast_uses_only_existing_purchase_and_today_not_next_observation():
    def scenario():
        p,view=invented()
        p.first=62
        p.days=p.calendar[p.first:]
        p.split=(p.days.year<2019).sum()
        p.rf=np.full(len(p.days),.0001)
        for t in range(63,135):
            j=8+t%9
            p.close[t-1,j,45]=106.
            p.close[t,j,9]=94.
            p.open[t,j,10]=94.
        return p,view
    p,view=scenario()
    rules426.obtain(p,view)
    with TemporaryDirectory(dir=TEMP) as path:
        root=Path(path)
        support.run(p,root,426)
        assert len(json.loads((root/'t.json').read_text()))>0
        check,other=scenario()
        verify426.reconstruct(check,other)
        verify426.analyze(check,root)
        _,rows=rules426.prepare(p)
        first=rows[0][0]
        assert first.x_at<first.order<first.fill<first.exit<first.known
        t=p.calendar.get_loc(str(first.day))
        p.metal[0][5][t+1]+=.25
        p.close[t+1,:,1]=70.
        _,altered=rules426.prepare(p)
        assert altered[0][0]==first
        assert [(r.day,r.symbol) for r in altered[0]]==[(r.day,r.symbol) for r in rows[0]]
