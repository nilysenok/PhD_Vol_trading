"""Independent provenance collision probes, no strategy run or market loader."""
from copy import deepcopy
from types import SimpleNamespace
import pandas as pd
import pytest
from unit_fixture44 import synthetic_market,D
import cel_run44 as RUN


def known_bundle():
    mk=synthetic_market()
    first=D.TICKERS[0]
    mk.ref['idx']=(mk.bars['D'][first].days.copy(),mk.bars['D'][first].c.copy())
    return SimpleNamespace(mode='razrabotka',mk=mk,svod=pd.DataFrame({'known':[1.]}))


def change_one(bundle,field):
    mk=bundle.mk;t=D.TICKERS[0];b=mk.bars['H4'][t]
    if field=='ref_idx':mk.ref['idx'][1][-1]+=1
    elif field=='ref_own':
        days,close=mk.ref['own'][t]
        mk.ref['own'][t]=(days.copy(),close.copy())
        mk.ref['own'][t][1][-1]+=1
    elif field=='cal':mk.cal['H4']=mk.cal['H4'][:-1].copy()
    elif field=='bar_cal':b.cal=b.cal.copy();b.cal[-1]-=1
    elif field=='fown':b.fown=b.fown.copy();b.fown[-1]=0
    elif field=='fmkt':b.fmkt=b.fmkt.copy();b.fmkt[-1]=0
    elif field=='market_rate':mk.rate=mk.rate.copy();mk.rate.iloc[-1]+=.01
    else:raise AssertionError(field)


@pytest.mark.parametrize('field',['ref_idx','ref_own','cal','bar_cal','fown','fmkt','market_rate'])
def test_manifest_changes_for_each_supplied_effective_input(tmp_path,field):
    original=known_bundle();changed=deepcopy(original)
    change_one(changed,field)
    # Reporting RF is fixed independently of the changed market-effective RF.
    report_rate=original.mk.rate.copy()
    first=RUN.development_ledger44(original,report_rate,tmp_path/'a'/'attempts.jsonl','known-a')
    second=RUN.development_ledger44(changed,report_rate,tmp_path/'b'/'attempts.jsonl','known-b')
    assert first.sourceSHA==second.sourceSHA
    assert first.inputSHA!=second.inputSHA, 'omitted effective input collision: '+field
