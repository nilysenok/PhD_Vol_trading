"""Additional bounded toy C105 edge oracles, no actual market/fit calls."""
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
from c104_independent_synthetic import bars,synthetic_view


def known(raw):
    ctx = importlib.import_module('c105_context').prepare(raw)
    for k,v in dict(P=10.,S1=9.,S2=8.,R1=11.,R2=12.,A=2.,Q0=20.,Cprev=10.,ready=True).items():
        ctx['levels'][k] = v
    return ctx


def check_context(tmp,monkeypatch):
    C = importlib.import_module('c105_context');O = importlib.import_module('c105_independent_context')
    pieces = []
    for j,day in enumerate(pd.bdate_range('2014-01-01',periods=25)):
        raw = bars([100+j,101+j],when=day+pd.Timedelta(hours=10),volume=0. if j==4 else 1.)
        raw.high += 2;raw.low -= 2;pieces.append(raw)
    raw = pd.concat(pieces,ignore_index=True);a = C.prepare(raw);o = O.prepare(raw)
    for key in ('P','S1','S2','R1','R2','A','Q0','ready'):
        np.testing.assert_array_equal(a['levels'][key],o['levels'][key])
    assert not a['levels'].ready.iloc[:42].any() and a['levels'].ready.iloc[42:].all()
    assert a['levels'].A.iloc[42]==5. and a['levels'].Q0.iloc[42]==2.
    modified = raw.copy();modified.loc[48:,['close','high','volume']] = 1e9
    b = C.prepare(modified)
    pd.testing.assert_frame_equal(a['levels'].iloc[:48],b['levels'].iloc[:48])


def check_hour_zero_gap(tmp,monkeypatch):
    S = importlib.import_module('c105_signals');O = importlib.import_module('c105_independent_signals')
    raw = bars(np.repeat([10,20,30,40,50],6),when='2020-01-03 10:00');raw.loc[23,'volume'] = 0.
    ctx = known(raw);a = S.hourly_values(ctx);o = O.hours(ctx)
    assert a[23]['J']==pytest.approx(o[23]['J']) and 29 in a
    E = importlib.import_module('c105_events');g = E.generate_basket({'T':raw},'S6-1',contexts={'T':ctx})['T']
    assert g['events'].signal_bar.tolist()==[29] # zero last bar had a reducer but no event/replay
    raw = raw.drop(index=8).reset_index(drop=True);ctx = known(raw)
    assert all(not np.isfinite(row['J']) for row in S.hourly_values(ctx).values()) and not O.hours(ctx)


def check_prefix_zero(tmp,monkeypatch):
    C = importlib.import_module('c105_context');O = importlib.import_module('c105_independent_context')
    raw = bars([10,20,100,30],volume=[1,1,0,2]);a = C.prepare(raw);o = O.prepare(raw)
    np.testing.assert_allclose(a['prefix'].W,[10,15,15,22.5]);np.testing.assert_allclose(a['prefix']['T'],[10,15,130/3,40])
    np.testing.assert_array_equal(a['prefix'].npos,[1,2,2,3])
    pd.testing.assert_frame_equal(a['prefix'],o['prefix'])


def check_node12(tmp,monkeypatch):
    X = importlib.import_module('c105_execution');O = importlib.import_module('c105_independent_execution')
    raw = bars([12.]*17);ctx = known(raw)
    fit = dict(valid=True,Q=np.ones((12,4)),n=np.full((12,4),60),fit_time=pd.Timestamp('2019-01-01'))
    e = dict(name='S5-3',signal_bar=0,eligible=True,cap_kind='six',lower=0.,R1=11.,A=2.,fit=fit)
    made = {'T':dict(events=pd.DataFrame([e]),states=pd.DataFrame(index=np.arange(len(raw))))}
    a = X.simulate_basket({'T':raw},made,contexts={'T':ctx})['T'];o = O.simulate({'T':ctx},made)['T']
    np.testing.assert_array_equal(a['position'],o['position'])
    assert a['ledger'].bar.tolist()==[1,13] and a['ledger'].reason.tolist()==['entry','node12']
    assert a['stops'].k.max()==11 # no out-of-range Q12 read


def check_durability(tmp,monkeypatch):
    A = importlib.import_module('c104_artifacts');R = importlib.import_module('c105_reproduce');store = A.RunStore(tmp/'run',{'synthetic':True})
    def fail():
        assert json.loads((store.root/'lifecycle.jsonl').read_text().splitlines()[-1])['status']=='START'
        raise KeyboardInterrupt('known toy interruption')
    with pytest.raises(KeyboardInterrupt):store.evaluate('S5-1','S5',fail)
    assert A.verify(store.root,require_complete=False)['status']=='INCOMPLETE'
    store.evaluate('S5-2','S5',synthetic_view);store.finish({'partial':True})
    with pytest.raises(ValueError):R.verify_artifacts(store.root) # incomplete inventory cannot become production PASS
    assert A.verify(store.root)['failed_attempts']==1


def check_own_guards(tmp,monkeypatch):
    O = importlib.import_module('c105_independent');old = tmp/'exists';old.mkdir();marker = old/'evidence';marker.write_bytes(b'preserve')
    def fail():raise AssertionError('loader before exclusive/proof guards')
    monkeypatch.setattr(O,'load_and_validate',fail)
    monkeypatch.setattr(sys,'argv',['c105_independent.py','--out',str(old)])
    with pytest.raises(FileExistsError):O.main()
    assert marker.read_bytes()==b'preserve'
    monkeypatch.setattr(sys,'argv',['c105_independent.py','--out',str(tmp/'new'),'--parent-go','','--synthetic-proof',str(tmp/'absent')])
    with pytest.raises(PermissionError):O.main()
    assert not (tmp/'new').exists()


def check_active_cohort(tmp,monkeypatch):
    X = importlib.import_module('c105_execution');O = importlib.import_module('c105_independent_execution')
    times = pd.to_datetime(['2020-01-03 11:00','2020-01-03 11:10','2020-01-03 11:20','2020-01-06 10:00','2020-01-06 10:10'])
    contexts = {}
    for i in range(9):
        raw = bars([9,9,9,10,10] if i==0 else [10]*5);raw.vremya=times
        contexts[str(i)] = known(raw)
        contexts[str(i)]['levels'].loc[3:,'P'] = 999.
    e = dict(name='S5-1',signal_bar=0,eligible=True,cap_kind='six',lower=0.,
             group={str(i):dict(P=10.,A=2.) for i in range(1,9)},base=dict(P=10.,A=2.))
    made = {t:dict(events=pd.DataFrame([e]) if t=='0' else pd.DataFrame(),states=pd.DataFrame(index=np.arange(5))) for t in contexts}
    a = X.simulate_basket({t:c['bars'] for t,c in contexts.items()},made,contexts=contexts)
    o = O.simulate(contexts,made)
    np.testing.assert_array_equal(a['0']['position'],o['0']['position'])
    assert a['0']['ledger'].bar.tolist()==[1,4] and a['0']['ledger'].reason.iloc[-1]=='relative_convergence'
    assert a['0']['campaigns'].iloc[0].base['P']==10. # active cohort/bases never daily reanchored
    rows = o['0']['exit_peers'];assert len(rows)==24 and rows.valid.all()
    assert (rows.quote_end <= rows.decision_time).all() and all(v['P']==10. for v in rows.frozen_base)
    assert o['0']['decisions'].action.tolist()==['event_observed']
    # Stale benchmark prevents a benchmark exit but cannot mask the independent price stop.
    for t in list(contexts)[1:]:contexts[t] = known(contexts[t]['bars'].iloc[:3].copy())
    contexts['0']['bars'].loc[3,'close']=-1.
    a = X.simulate_basket({t:c['bars'] for t,c in contexts.items()},made,contexts=contexts)
    assert a['0']['ledger'].reason.iloc[-1]=='lower'


def check_own_centre_artifacts(tmp,monkeypatch):
    C = importlib.import_module('c105_independent');B = importlib.import_module('c104_independent_book')
    sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'scripts/diap'))
    raw = bars(np.arange(14)+100.,when='2020-01-03 10:00');raw['div'] = 0.
    ctx = known(raw);ctx['levels']['P'] = 90.;ctx['levels']['R1'] = 200.
    market = dict(bary={'T':ctx['bars']},bumagi=['T'],stavka=pd.Series([.1],index=pd.to_datetime(['2020-01-03'])))
    result = C.centre(market,'S5-2',tmp/'centre',{'T':ctx})
    assert result['views']['primary']['position_sha256']['T']
    expected = np.r_[np.zeros(10),np.ones(4)]
    np.testing.assert_array_equal(np.load(tmp/'centre/primary/T_position.npy'),expected)
    assert pd.read_parquet(tmp/'centre/T_events.parquet').signal_bar.tolist()==[9]
    assert {'T_fits.parquet','T_paper_labels.parquet','T_paper_transitions.parquet','T_paper_nodes.parquet','T_decisions.parquet','T_stops.parquet','T_exit_peers.parquet'} <= {p.name for p in (tmp/'centre').iterdir()}
    ledger = pd.read_parquet(tmp/'centre/T_ledger.parquet');assert ledger.fee.sum()==.0005


def check_mutation_matrix(tmp,monkeypatch):
    suite = next(module for name,module in sys.modules.items() if name.endswith('test_c105_research'))
    M = importlib.import_module('c105_models');X = importlib.import_module('c105_execution')
    for kind in ('purge','endtie','zero_reward','fallback','active_fit'):
        with monkeypatch.context() as patch:
            fit,exit_ = M.fit_bellman,X.exit_reason
            if kind in ('purge','endtie'):
                patch.setattr(M,'selected_episodes',lambda eps,time,N:list(eps)[-int(N):])
                check = suite.test_cold_min60_closed_whole_labels_and_strict_midnight_purge if kind=='purge' else suite.test_closed_end_sort_entry_tie_and_future_corruption_cannot_rewrite_policy
            elif kind=='zero_reward':
                def drop(eps,*a,**k):
                    import copy
                    eps = copy.deepcopy(eps)
                    for e in eps:e['transitions'] = [t for t in e['transitions'] if t['g'] != 0]
                    return fit(eps,*a,**k)
                patch.setattr(M,'fit_bellman',drop)
                check = suite.test_zero_reward_is_counted_and_unsupported_cell_does_not_invalidate_fit
            elif kind=='fallback':
                def fallback(eps,*a,**k):
                    return fit([e for e in eps if np.isfinite(e['prices']).all()],*a,**k)
                patch.setattr(M,'fit_bellman',fallback)
                check = lambda:suite.test_selected_bad_episode_invalidates_without_old_replacement('price_nan')
            else:
                def replace(state,*a,**k):
                    state['current']['fit']['Q'] = np.zeros((12,4))
                    return exit_(state,*a,**k)
                patch.setattr(X,'exit_reason',replace)
                check = suite.test_active_bellman_fit_and_barriers_frozen_despite_new_nofit_and_nan_levels
            with pytest.raises(AssertionError):check()


def check_separate_models(tmp,monkeypatch):
    E = importlib.import_module('c105_events');O = importlib.import_module('c105_independent_signals')
    pieces = []
    for day in pd.bdate_range('2018-01-01',periods=61):
        raw = bars([10,11.1,8,10],when=day+pd.Timedelta(hours=11));raw.open = [10,11.1,100,110];pieces.append(raw)
    trained = known(pd.concat(pieces,ignore_index=True))
    contexts = {'T00':trained,**{f'T{i:02}':known(pieces[-1].copy()) for i in range(1,17)}}
    a = E.generate_basket({t:c['bars'] for t,c in contexts.items()},'S5-3',contexts=contexts)
    o = O.generate(contexts,'S5-3',120)
    assert a['T00']['events'].iloc[-1].eligible and o['T00']['events'].iloc[-1].eligible
    for ticker in list(contexts)[1:]:
        assert not a[ticker]['events'].eligible.any() and not o[ticker]['events'].eligible.any()
        assert not a[ticker]['fits'].n.any() and not o[ticker]['fits'].n.any()
