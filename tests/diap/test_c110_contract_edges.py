"""C110 causal prefix, observed-clock zero-volume and frozen-entry edge oracles."""
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'docs/plany/diap/krugi'),str(ROOT/'scripts/diap')]
from .test_c110_research import fake,execution_fixture


@pytest.mark.parametrize('key',['volume','close','high'])
@pytest.mark.parametrize('value',[np.nan,np.inf])
def test_zero_volume_is_not_an_escape_from_defined_clock_corruption(key,value):
    from c110_independent_execution import simulate as own
    from c110_execution import simulate as author
    ctx,generated=execution_fixture(['2021-01-08 11:00','2021-01-08 11:10','2021-01-09 07:00'],[14,15,15],[100,100,0])
    ctx['bars'].loc[2,key]=value
    generated['events']['strategy']='S5';generated['events']['reason']='ready'
    for simulate in (own,author):
        with pytest.raises(ValueError):simulate(ctx,generated,'S5-3')


@pytest.mark.parametrize('volume',[0.,-1.])
def test_finite_nonpositive_clock_volume_keeps_state_without_losing_calendar(volume):
    from c110_independent_clock import campaign,observe_open,observe_close
    event={'source_id':'B0|S5|T|2021-01-08T11:10:00','Q0':100.,'L_star':12.}
    state=campaign(event,pd.Timestamp('2021-01-08 11:10'),1,'S5-3','DETERMINISTIC')
    row=SimpleNamespace(den=pd.Timestamp('2021-01-09'),volume=volume,high=15.,low=15.,close=15.)
    observe_open(state,pd.Timestamp('2021-01-09 07:00'))
    assert observe_close(state,row) is None and state['V']==state['S']==0.
    assert state['clock_start_date']==pd.Timestamp('2021-01-09')


@pytest.mark.parametrize('strategy',['S5','S6'])
def test_native_source_prefix_invariant_to_finite_future_same_day_and_later_values(strategy):
    from c110_independent_source import prepare,generate
    raw,date=fake(21,('10:00:00','11:00:00','11:10:00','11:20:00','11:30:00'),(10.,15.,10.,15.,10.))
    boundary=date+pd.Timedelta(hours=11,minutes=10)
    before=generate(prepare(raw,'T'),strategy)['events']
    altered=raw.copy();future=altered.vremya>=boundary
    altered.loc[future,['open','high','low','close']]*=123.
    altered.loc[future,'volume']*=71.
    after=generate(prepare(altered,'T'),strategy)['events']
    a=before.loc[before.signal_time<=boundary].reset_index(drop=True)
    b=after.loc[after.signal_time<=boundary].reset_index(drop=True)
    assert len(a)>0
    pd.testing.assert_frame_equal(a,b,check_exact=True)


def test_actual_execution_prefix_and_frozen_entry_fit_survive_next_year_bad_unused_model():
    from c110_independent_execution import simulate
    ctx,generated=execution_fixture(['2021-12-31 11:00','2021-12-31 11:10','2022-01-01 07:00','2022-01-03 10:30'],[14,15,16,17],[100,100,20,20])
    models={2021:dict(status='COLD_TRAIN',n=0,model=None,model_id='entry-snapshot',cutoff='2021-01-01'),
            2022:dict(status='VALID',n=1000,model={'corrupt-unused':float('nan')},model_id='must-not-be-read',cutoff='2022-01-01')}
    before=simulate(ctx,generated,'S5-1',models)
    assert before['position'].tolist()==[0.,1.,1.,0.]
    assert before['modes'].model_id.tolist()==['entry-snapshot']
    assert before['mode_states'].iloc[2].model_id=='entry-snapshot'
    ctx['bars'].loc[3,['open','high','low','close']]=700.
    after=simulate(ctx,generated,'S5-1',models)
    assert np.array_equal(before['position'][:3],after['position'][:3])
    assert after['ledger'].iloc[-1].price==700.


def test_current_missing_features_do_not_turn_into_cold_B0():
    from c110_independent_models import predict
    snapshot=dict(status='COLD_TRAIN',n=0,model=None,model_id='cold')
    event=dict(feature_ready=False,X4=[0.,0.,0.,0.],ticker='T')
    assert predict(snapshot,event)==dict(mode='NO_FEATURE',accepted=False,model_id='cold')
