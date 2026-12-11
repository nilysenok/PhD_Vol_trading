"""Additional pure C106 cap/participation known answers, no history reads."""
import importlib
import sys
import numpy as np
import pandas as pd


def suite():
    return next(m for name,m in sys.modules.items() if name.endswith('test_c106_research'))


def check_cap_alpha(tmp,monkeypatch):
    T = suite();M = importlib.import_module('c106_mixture')
    from c106_independent_mixture import simulate
    b = T.raw([100]*6,volume=[1,1,0,1,1,1])
    b.vremya = pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-06 11:00','2020-01-06 11:10','2020-01-06 11:20','2020-01-06 11:30'])
    one = T.unit_events([dict(bar=0,stop=90.,target=110.)]);two = T.unit_events([dict(bar=3,stop=90.,target=110.)])
    a1,o1 = T.shadow_pair(b,one);a2,o2 = T.shadow_pair(b,two)
    alpha = T.alpha_table(b);alpha.loc[1,['a0','a1','a2']] = [.1,.7,.2]
    a = M.simulate(b,a1,a2,alpha);o = simulate(b,o1,o2,alpha)
    np.testing.assert_array_equal(a['position'],[0,.4,0,0,0,0]);np.testing.assert_array_equal(a['position'],o['position'])
    assert a['ledger'].bar.tolist()==[1,2] and a['ledger'].reason.iloc[-1]=='cap'
    assert a['masks'].blocked_day.iloc[-1]==pd.Timestamp('2020-01-06')
    assert a2['position'][4]==1 and a['position'][4]==0 #shadow continues afteractual blocked


def check_cap_pending(tmp,monkeypatch):
    T = suite();M = importlib.import_module('c106_mixture')
    b = T.raw([100]*4,when='2020-01-03 17:40')
    one = T.unit_events([dict(bar=0,stop=90.,target=110.)]);two = T.unit_events([dict(bar=1,stop=90.,target=110.)])
    a1,_ = T.shadow_pair(b,one);a2,_ = T.shadow_pair(b,two)
    a = M.simulate(b,a1,a2,T.alpha_table(b))
    np.testing.assert_array_equal(a['position'],[0,.4,0,0])
    assert a['ledger'].bar.tolist()==[1,2] and not a2['position'].any()
    assert a['ledger'].fee.sum()==.0004


def check_zero_alpha(tmp,monkeypatch):
    T = suite();M = importlib.import_module('c106_mix_state');state = M.initial_state()
    alpha = {0:.5,1:0.,2:.5};time = pd.Timestamp('2020-01-03 12:00')
    batch = [dict(expert=1,campaign_id='old',potential=True,entry_eligible=True)]
    intent = M.admit_intents(state,batch,alpha,time)
    assert not intent['intents'][1]
    d = T.directive(1,identity='old');d['admission_intent']=False
    a = T.open_pair(intent['state'],[d],alpha)
    assert a['target']==0 and a['state']['participants'][1] is None
    hold = T.directive(1,'HOLD','old',intent=False,executed=False)
    b = T.open_pair(a['state'],[hold],{0:.2,1:.3,2:.5},time='2020-01-03 12:10')
    assert b['target']==0 and b['state']['participants'][1] is None


def check_prefix_dual_mix(tmp,monkeypatch):
    T = suite();X = importlib.import_module('c106_execution');M = importlib.import_module('c106_mixture')
    b = T.raw([100,100,110,110,110]);one=T.unit_events([dict(bar=0,stop=90.,target=105.)]);two=T.unit_events([dict(bar=2,stop=90.,target=120.)])
    full1 = X.simulate(b,one,2014);full2 = X.simulate(b,two,2014)
    full = M.simulate(b,full1,full2,T.alpha_table(b))
    for stop in range(1,len(b)+1):
        prefix = b.iloc[:stop].copy();e1 = T.unit_events(one['events'][one['events'].bar<stop].to_dict('records'));e2=T.unit_events(two['events'][two['events'].bar<stop].to_dict('records'))
        a = X.simulate(prefix,e1,2014);c = X.simulate(prefix,e2,2014)
        np.testing.assert_array_equal(a['position'],full1['position'][:stop]);np.testing.assert_array_equal(c['position'],full2['position'][:stop])
        mixed = M.simulate(prefix,a,c,T.alpha_table(prefix))
        np.testing.assert_array_equal(mixed['position'],full['position'][:stop])


def check_runner_guards(tmp,monkeypatch):
    import pytest
    O=importlib.import_module('c106_independent');R=importlib.import_module('c106_reproduce')
    out=tmp/'exists';out.mkdir();(out/'keep').write_bytes(b'old')
    def forbidden():raise AssertionError('loader invoked before gate')
    monkeypatch.setattr(O,'load_and_validate',forbidden)
    monkeypatch.setattr(sys,'argv',['own','--out',str(out)])
    with pytest.raises(FileExistsError):O.main()
    assert (out/'keep').read_bytes()==b'old'
    monkeypatch.setattr(sys,'argv',['own','--out',str(tmp/'new'),'--parent-go','C106_ROOT_GO','--synthetic-proof',str(tmp/'fake')])
    monkeypatch.setattr(R,'proof_guard',lambda *_:dict(synthetic=dict(code_sha256={})))
    with pytest.raises(PermissionError):O.main()
    assert not (tmp/'new').exists()
