"""A02 warm-source regression, strict routes, keys and real-O1 guards."""
from pathlib import Path
import sys,copy
import pytest
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'docs/plany/diap/krugi'))
from revision_market_check02 import derive
from revision_market_check02_fixtures import books
from revision_market_check import derive as original


@pytest.fixture(scope='module')
def inputs():return books()


def test_original_refuses_legitimate_C124_warm(inputs):
    with pytest.raises(ValueError,match='Source inventories differ'):original(inputs)


def test_02_accepts_legitimate_warm_excludes_all_warm_F(inputs):
    out=derive(inputs);assert len(out['F'])==176 and out['F'].signal.ge('2015-01-01').all()
    assert {k:len(v) for k,v in out.items()}==dict(D=1836,T=110,F=176,H=241,J=204,L=299,P=1782,R=153)


@pytest.mark.parametrize('which',('missing_R','legacy_warm_decision','legacy_route','legacy_order_route','legacy_ledger_route','warm_selected','warm_reason','missing_warm','order_ticker','ledger_ticker','decision_bar','order_source_bar','open_bar','event_start','event_bar','legacy_event_reason'))
def test_02_strict_join_corruptions(inputs,which):
    value=copy.deepcopy(inputs);i=0 if which.startswith('legacy') or which in ('missing_R','event_start','event_bar') else 4;t=value[i]
    if which=='missing_R':t['decisions']=t['decisions'].iloc[1:]
    elif which=='legacy_warm_decision':
        e=t['events'].loc[t['events'].signal_time<pd.Timestamp('2015-01-01')].iloc[0];row=dict(ticker=e.ticker,decision_time=e.signal_time,route='NIGHT',selected=False,reason='warmup');t['decisions']=pd.concat([t['decisions'],pd.DataFrame([row])],ignore_index=True)
    elif which=='legacy_route':t['decisions'].loc[0,'route']='EARLY'
    elif which=='legacy_order_route':t['orders'].loc[0,'route']='EARLY'
    elif which=='legacy_ledger_route':t['ledger'].loc[0,'route']='EARLY'
    elif which=='warm_selected':t['decisions'].loc[t['decisions'].reason=='warmup','selected']=True
    elif which=='warm_reason':t['decisions'].loc[t['decisions'].reason=='warmup','reason']='blocked'
    elif which=='missing_warm':t['decisions']=t['decisions'].loc[t['decisions'].reason!='warmup']
    elif which=='order_ticker':t['orders'].loc[0,'ticker']='ALRS'
    elif which=='ledger_ticker':t['ledger'].loc[0,'source_id']=t['ledger'].loc[t['ledger'].ticker=='ALRS','source_id'].iloc[0]
    elif which=='decision_bar':t['decisions'].loc[0,'bar']+=1
    elif which=='order_source_bar':t['orders'].loc[0,'bar']+=1
    elif which=='open_bar':t['orders'].loc[0,'open_bar']+=1
    elif which=='event_start':t['events'].loc[0,'signal_start']+=pd.Timedelta(minutes=1)
    elif which=='event_bar':t['events'].loc[0,'bar']+=1
    else:t['events'].loc[0,'reason']='day'
    with pytest.raises(ValueError):derive(value)
