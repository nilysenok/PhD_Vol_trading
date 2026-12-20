"""Fixed prior ranking, later confirmation and next-day release."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
from types import SimpleNamespace
import numpy as np
import pytest
from series10 import support,rules425,verify425,parallel,verify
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
    assert sheet(425)==(FOLDER/'VIEWS425.csv').read_text()
    a=list(rows(425).values())
    assert len(a)==957 and sum(v[0]=='screen' for v in a)==176
    assert sum(v[4]=='primary' for v in a)==3


from series10.test_metals import invented
from series10.fictitious import make
from dataclasses import replace


def test_all_metal_books_and_both_deliveries(monkeypatch):
    from series10.commodity import gross_check
    p,view=invented()
    rules425.obtain(p,view)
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
        support.run(p,loc,425)
        module=enriched(rules425)
        sc,attr,spec=parallel.collect([parallel.calculate(p,425,root,g) for g in parallel.slices()])
        judge(sc,module.PAIRS,425)
        result=dict(number=425,spec=spec,groups=module.GROUPS,pairs=module.PAIRS,scenarios=sc,
                    reference_sha=sha(loc/'calendar02a/reference.npz'),attribution=attr)
        decide(result,module)
        write(root/'summary.json',result)
        gross_check(root,loc)
        verify425.delay_proof(root)
        pre=json.loads((loc/'screen.json').read_text())
        data=json.loads((root/'summary.json').read_text())
        delta=json.loads((root/'comparison.json').read_text())
        dist=outcomes(425,pre,data,dict(screen='predictions',run='fake'))
        regs=list(csv.DictReader(dist.splitlines()))
        assert len(regs)==957 and sum(r['family']=='primary' for r in regs)==3
        assert 'OUTCOMES425.csv' in appendix(425,pre,data,'predictions',delta,dist)
        records=[dict(id='fake',state='START'),
                 dict(id='fake',state='COMPLETE',output={f.name:sha(f) for f in root.iterdir()})]
        (loc/'journal.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        check,other=invented()
        verify425.reconstruct(check,other)
        verify425.analyze(check,loc)
        result=verify.audit(check,'fake',425,root,loc,tuple(sc))
        assert result['comparisons']==528 and len(result['totals'])==11



def setting():
    p,view=invented()
    rules425.obtain(p,view)
    r,h=rules425.source(p)
    i,j=map(int,np.column_stack(np.where(r.signal))[0])
    slot=int(h[i,j])
    old=p.close[i-61:i,j,45]
    for k in (14,15):
        p.close[i-61:i,k,45]=old*(1.+(-1.)**np.arange(61)*.001)
        p.close[i,k,slot-3:slot+3]=p.open[i,k,slot-3]
    assert rules425.select(p,i,j)[1]==14
    assert verify425.match(p,i,j,slot)==rules425.pair(p,i,j,slot)
    p.close[i,j,slot:slot+3]=98.
    for lag in (0,1):
        ids,_,_,f,_,codes,fit=p.metal[lag]
        f[i:i+2]=0.
        codes[i:i+2]=-.02
        fit[i:i+2,j]=[0.,0.,0.,1.]
        fit[i:i+2,14]=[0.,0.,0.,0.]
    return p,r,h,i,j,slot


def test_history_tie_missing_and_choice_unchanged():
    p,r,h,i,j,t=setting()
    p.close[i:,14:,45]=999.
    assert verify425.match(p,i,j,t)==rules425.pair(p,i,j,t)
    assert rules425.select(p,i,j)[1]==14
    p.present[i,14,t-2]=False
    p.close[i,14,t-2]=np.nan
    assert verify425.match(p,i,j,t) is rules425.pair(p,i,j,t) is None
    a=rules425.choices(p,r,h)
    assert a['X'].accept[i,j] and not any(a[key].accept[i,j] for key in 'ABCTY')
    p.close[i-61:i,14,45]=p.close[i-61:i,j,45]
    assert rules425.select(p,i,j)[1]==15


@pytest.mark.parametrize('lag',[0,1])
def test_wait_and_future_observation(lag):
    p,r,h,i,j,t=setting()
    p.open[i,j,t+lag]=p.close[i,j,t-1]
    p.open[i,j,t+3+lag]=98.
    def trial():
        a=rules425.choices(p,r,h)
        b=mixed(p,a,Scenario(delay=lag),rules425.GROUPS)
        return {key:v[(v['day']==i-p.first)&(v['j']==j)][0] for key,v in b.items()}
    a=trial()
    assert a['T']['q'] and a['T']['sell']==224 and a['C']['sell']==62
    assert a['B']['q'] and a['B']['buy']==t+3+lag and a['A']['q']
    p.metal[0][5][i+1]=.02
    b=trial()
    assert b['C']['sell']==224 and b['N']['sell']==62
    for field in ('buy','guard','posted','q','debit','o'):
        assert a['C'][field]==b['C'][field]
    p.open[i,j,t+lag]=200.
    c=trial()
    assert c['B']['q']==a['B']['q'] and not c['C']['q'] and not c['C']['future_net'].any()
    p.open[i,j,t+3+lag]=200.
    z=trial()
    assert z['B']['status']=='guard' and z['B']['posted']==a['B']['posted']
    p.present[i,14,t+1]=False
    p.close[i,14,t+1]=np.nan
    b=trial()
    assert b['B']['status']=='filter' and not b['B']['posted']
    p.metal[0][5][i]=r.shock[i,j]
    assert not rules425.choices(p,r,h)['A'].accept[i,j]
    p.metal[0][5][i]=0.
    z=rules425.choices(p,r,h)
    assert z['B'].accept[i,j] and not z['W'].accept[i,j] and p.band[0][i,j]=='zero'
    p.metal[0][0][i]=0
    z=rules425.choices(p,r,h)
    assert z['W'].accept[i,j] and p.band[0][i,j]=='no_update'
    assert p.entries['W'][i,j]==t
