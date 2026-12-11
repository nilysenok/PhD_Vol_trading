"""Protocol-only: fake producer, real ledger guards, no strategy calculation."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from test_trend_cel44_manifest_collision import known_bundle,change_one
from test_trend_cel44_unit_ledger import records
import cel_run44 as RUN
import cel_grid44 as G
from unit_fixture44 import D


def context(tmp):
    bundle=known_bundle();rate=bundle.mk.rate.copy()
    ledger=RUN.development_ledger44(bundle,rate,tmp/'attempts.jsonl','knownmutation')
    return bundle,rate,ledger


def test_direct_guard_rejects_posthash_effective_input_change(tmp_path):
    bundle,rate,ledger=context(tmp_path)
    ledger.assert_inputs(bundle,rate)
    change_one(bundle,'ref_idx')
    with pytest.raises(ValueError,match='input state changed'):
        ledger.assert_inputs(bundle,rate)
    assert RUN.attempt_count44(ledger.path)==0


def fake_financial_context(monkeypatch,bundle):
    zero=np.zeros((2,17));wc=SimpleNamespace(P=zero.copy(),G=zero.copy(),
        C=zero.copy(),M=np.ones((2,17),bool),scale=1.)
    monkeypatch.setattr(RUN.M,'rows_of',lambda *a,**kw:np.ones(2,bool))
    monkeypatch.setattr(RUN.PICK,'orig_share',lambda *a:50.)
    monkeypatch.setattr(RUN.R6,'eval6',lambda *a,**kw:{'sharpe':1.})
    monkeypatch.setattr(RUN.R4,'port_dd',lambda *a:0.)
    monkeypatch.setattr(RUN.R24,'market_of',lambda *a:(bundle.mk,{}))
    monkeypatch.setattr(RUN.M,'ticker_rows',lambda *a:pd.DataFrame(
        {'ticker':D.TICKERS,'win_rate':np.full(17,50.)}))
    monkeypatch.setattr(RUN.R32,'point_stats32',lambda *a:{})
    monkeypatch.setattr(RUN.S,'diagnostics',lambda *a:{})
    monkeypatch.setattr(RUN.S,'bar_weight_stats',lambda *a:{})
    return wc


@pytest.mark.parametrize('when',['before_reference','inside_reference','inside_fullpoint'])
def test_real_guards_stop_before_return_append_and_completed(tmp_path,monkeypatch,when):
    bundle,rate,ledger=context(tmp_path)
    wc=fake_financial_context(monkeypatch,bundle)
    calls=[];append_results=[]
    first=G.krug44()[0].name
    if when=='before_reference':change_one(bundle,'ref_idx')
    def producer(bundle,pt):
        calls.append(pt.name)
        if (when=='inside_reference' and pt.name==G.CONTROL) or (
                when=='inside_fullpoint' and pt.name==first):
            change_one(bundle,'ref_idx')
        return wc,wc
    monkeypatch.setattr(RUN.R13,'wides13',producer)
    with pytest.raises(ValueError,match='input state changed'):
        result=RUN.run_krug44(bundle,rate,pd.DataFrame(),51.882352941176464,
                            log=lambda *a:None,ledger=ledger)
        append_results.append(result)  # Caller cannot append an unavailable result.
    assert append_results==[]
    rows=records(ledger.path) if ledger.path.exists() else []
    assert not any(r['status']=='completed' for r in rows)
    if when=='inside_fullpoint':
        assert calls==[G.CONTROL,first]
        assert [r['status'] for r in rows]==['started']
        assert rows[0]['point_name']==first
        assert RUN.attempted_names44(ledger.path)=={first}
    else:
        assert calls==([] if when=='before_reference' else [G.CONTROL])
        assert rows==[] and RUN.attempt_count44(ledger.path)==0
